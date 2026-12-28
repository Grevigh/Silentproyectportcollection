#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>
#include <dxgiformat.h>
#include "gpu/vertex.h"
#include "core/log.h"

// Session-only calibration. UI publishes a command, never touches renderer memory.
namespace br::studio {
enum Mode { Off, Scan, Hide, Replace };
inline std::atomic<int> mode{Off}, selected{0}, available{0};
inline std::atomic<bool> loaded{false};
enum Result { Idle, Empty, Missing, Rejected, Hidden, Applied };
inline std::atomic<int> result{Idle};

struct Point { float x,y,z; };
struct Mesh {
    std::vector<Point> points;
    std::vector<uint32_t> indices;
    bool read(const std::filesystem::path& path) {
        std::ifstream in(path,std::ios::binary|std::ios::ate);
        if (!in || in.tellg()<16 || in.tellg()>6000196) return false;
        std::vector<uint32_t> words(size_t(in.tellg())/4);
        if (std::streamoff(words.size()*4)!=in.tellg()) return false;
        in.seekg(0);
        if (!in.read(reinterpret_cast<char*>(words.data()),words.size()*4)) return false;
        // StudioRig uses Java DataOutputStream (big endian). Android ARM64 is LE.
        for (auto& v:words) v=__builtin_bswap32(v);
        uint32_t n=words[1], count=words[2];
        if (words[0]!=0x52494701 || n<3 || n>150000 || !count || count>600000 || count%3 ||
            words.size()!=49+6*n+count) return false;
        std::vector<Point> xyz(n);
        for (unsigned i=0;i<n;i++) {
            auto& p=xyz[i];
            std::memcpy(&p,&words[49+i*6],12);
            if (!(std::abs(p.x)<=1 && std::abs(p.y)<=1 && std::abs(p.z)<=2)) return false;
        }
        auto start=words.end()-count;
        if (*std::max_element(start,words.end())>=n) return false;
        points.swap(xyz); indices.assign(start,words.end());
        return true;
    }
};

// Match topology and declaration, never a guest address (buffers are recycled).
// Only explicitly selected draw signatures are eligible. Reuse all of the
// game's native vertex attributes except position, including skin weights/indices.
class Adapter {
    struct Candidate { uint64_t key; unsigned count; unsigned hits; };
    Mesh model;
    std::vector<Candidate> scanning, choices;
    std::vector<uint8_t> stream;
    uint64_t bound=0;
    int current=Off, slot=0;
    bool consumed=false;
    unsigned scanFrames=0, misses=0;

    static uint64_t signature(const gpu::Assembled& a) {
        uint64_t h=1469598103934665603ULL;
        auto mix=[&](uint32_t x){ h=(h^x)*1099511628211ULL; };
        mix(a.regs); mix(a.vertex_count); mix(a.index_count); mix(a.index_count ? 0 : a.draw_count); mix(a.strip); mix(a.buffers[0].stride);
        for (int i=0;i<16;i++) if (a.regs&(1<<i)) mix(a.elements[i].format|(a.elements[i].offset<<8));
        const auto* data=static_cast<const uint8_t*>(a.index_src);
        for (unsigned i=0;i<a.index_count;i++) {
            uint32_t index=0;
            unsigned size=a.index16?2:4;
            std::memcpy(&index,data+i*size,size);
            mix(index+a.base_vertex);
        }
        return h;
    }

    bool bind(const gpu::Assembled& a) {
        const auto& vb=a.buffers[0];
        const size_t size=model.points.size()*vb.stride;
        if (size>6u*1024*1024 || !size) return false;
        auto at=[&](unsigned i){ Point p; std::memcpy(&p,vb.src+i*vb.stride+a.elements[0].offset,12); return p; };
        Point lo=at(0), hi=lo;
        for (unsigned i=0;i<a.vertex_count;i++) {
            Point p=at(i);
            if (!(std::abs(p.x)<1e7f && std::abs(p.y)<1e7f && std::abs(p.z)<1e7f)) return false;
            lo={std::min(lo.x,p.x),std::min(lo.y,p.y),std::min(lo.z,p.z)};
            hi={std::max(hi.x,p.x),std::max(hi.y,p.y),std::max(hi.z,p.z)};
        }
        float height=hi.y-lo.y;
        if (!(height>1e-5f) || hi.x-lo.x>height*2 || hi.z-lo.z>height*2) return false;
        Point center{(lo.x+hi.x)*.5f,(lo.y+hi.y)*.5f,(lo.z+hi.z)*.5f};
        // Nearest native influence in a bounded voxel grid. Flood empty cells
        // once instead of searching every original vertex per replacement vertex.
        constexpr int D=40;
        auto cell=[&](Point p){
            auto axis=[&](float v){return int(std::clamp(v/height*.8f+.5f,0.f,1.f)*(D-1));};
            return axis(p.x-center.x)+D*(axis(p.y-center.y)+D*axis(p.z-center.z));
        };
        std::vector<int> grid(D*D*D,-1), queue;
        queue.reserve(grid.size());
        for (unsigned i=0;i<a.vertex_count;i++) {
            int c=cell(at(i));
            if (grid[c]<0) { grid[c]=int(i); queue.push_back(c); }
        }
        for (size_t i=0;i<queue.size();i++) {
            int c=queue[i];
            for (int step:{1,D,D*D}) for (int sign:{-1,1}) {
                int axis=c/step%D+sign, next=c+sign*step;
                if (axis>=0 && axis<D && grid[next]<0) { grid[next]=grid[c]; queue.push_back(next); }
            }
        }
        stream.resize(size);
        for (size_t i=0;i<model.points.size();i++) {
            Point p=model.points[i];
            p={center.x+p.x*height,center.y-p.y*height,center.z-p.z*height};
            auto* dst=stream.data()+i*vb.stride;
            std::memcpy(dst,vb.src+grid[cell(p)]*vb.stride,vb.stride);
            std::memcpy(dst+a.elements[0].offset,&p,12);
        }
        return true;
    }
public:
    void init(const std::filesystem::path& dir,const char* game) {
        // James and Heather use resource overlays. Ignore legacy scan caches.
        loaded=std::strcmp(game,"sh3")!=0 && std::strcmp(game,"sh2")!=0 && model.read(dir/(std::string(game)+"-studio.rig"));
        mode=Off; available=0; bound=0; current=Off;
    }
    void frame() {
        if ((current==Hide || current==Replace) && !consumed && mode==current && selected==slot && ++misses==30) {
            result=Missing;
            LOGI("studio: mesh %d not visible for 30 frames",slot+1);
        }
        if (current==Scan && mode==Scan && (!scanning.empty() || ++scanFrames>=90)) {
            choices.clear();
            choices.swap(scanning);
            scanning.clear();
            std::sort(choices.begin(),choices.end(),[](auto a,auto b){return a.count>b.count;});
            result=choices.empty()?Empty:Idle;
            LOGI("studio: scan found %zu unique mesh candidates",choices.size());
            selected=0; available=int(choices.size());
            int expected=Scan; mode.compare_exchange_strong(expected,Off);
        }
        if (mode!=current || selected!=slot || consumed) misses=0;
        current=mode.load(); slot=selected.load(); consumed=false;
        if (current!=Scan) scanFrames=0;
        if (current==Scan || current==Off) bound=0;
        if (current!=Scan) scanning.clear();
    }
    // Return true only for the temporary isolate/hide test.
    bool draw(gpu::Assembled& a) {
        if (current==Off || !loaded || a.pretransformed || a.topology!=gpu::Topology::Triangles ||
            (a.index_count && !a.index_src) || a.vertex_count<3 || a.vertex_count>65536 ||
            a.buffer_count!=1 || !(a.regs&1) || a.elements[0].buffer!=0 || !a.buffers[0].src) return false;
        const auto& vb=a.buffers[0];
        auto fmt=a.elements[0].format;
        if ((fmt!=DXGI_FORMAT_R32G32B32_FLOAT && fmt!=DXGI_FORMAT_R32G32B32A32_FLOAT) ||
            vb.stride>256 || vb.stride<a.elements[0].offset+12u || vb.bytes<a.vertex_count*vb.stride) return false;
        const unsigned count=a.index_count ? a.index_count : a.draw_count;
        if (count<60 || count>150000 || (!a.index_count && count>a.vertex_count)) return false;
        if (current!=Scan && (slot<0 || size_t(slot)>=choices.size() || choices[slot].count!=count)) return false;
        uint64_t key=signature(a);
        if (current==Scan) {
            for (auto& c:scanning) if (c.key==key) { ++c.hits; return false; }
            if (scanning.size()<512) scanning.push_back({key,count,1});
            return false;
        }
        if (choices[slot].key!=key) return false;
        consumed=true;
        if (current==Hide) {
            if (result!=Hidden && mode==Hide && selected==slot) {
                result=Hidden;
                LOGI("studio: hiding mesh %d (%u vertices, %u indices, %u passes at scan)",
                     slot+1,a.vertex_count,a.index_count,choices[slot].hits);
            }
            return true;
        }
        if (bound!=key) {
            if (!bind(a)) {
                LOGI("studio: bind failed for mesh %d, vertex count=%u stride=%u",slot+1,a.vertex_count,vb.stride);
                if (mode==Replace && selected==slot) { result=Rejected; mode=Off; }
                return false;
            }
            bound=key;
        }
        if (result!=Applied && mode==Replace && selected==slot) {
            result=Applied;
            LOGI("studio: geometry substituted for mesh %d (%zu vertices)",slot+1,model.points.size());
        }
        a.buffers[0]={stream.data(),uint32_t(stream.size()),vb.stride};
        a.vertex_count=uint32_t(model.points.size());
        a.index_src=model.indices.data(); a.index_count=uint32_t(model.indices.size());
        a.draw_count=0; a.base_vertex=0; a.index16=false; a.strip=false;
        return false;
    }
    bool transient(const void* ptr) const { return ptr==stream.data(); }
};
} // namespace br::studio
