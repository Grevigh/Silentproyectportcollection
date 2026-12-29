package com.shcollection.port;

import java.nio.*;
import java.util.*;
import org.json.*;
import static com.shcollection.port.StudioRig.check;

final class StudioGlb {
    private final JSONObject root;
    private final ByteBuffer bin;
    private final JSONArray nodes;
    private final Map<Integer,Integer> humanoid=new HashMap<>();
    private final Set<Integer> visited=new HashSet<>();
    private interface Part { void write(StudioRig rig) throws Exception; }
    private final List<Part> parts=new ArrayList<>();
    private int n,count,rawCount,rawVertices,imageBytes;
    private final Map<Integer,Integer> images=new HashMap<>();
    private final Map<Integer,int[]> skins=new HashMap<>();
    private final Map<Integer,Integer> parents=new HashMap<>();
    private final Map<int[],int[]> jointParents=new HashMap<>();
    private final List<Part> infer=new ArrayList<>(), apply=new ArrayList<>();

    StudioGlb(ByteBuffer data) throws Exception {
        data.order(ByteOrder.LITTLE_ENDIAN);
        check(data.getInt()==0x46546c67 && data.getInt()==2 && data.getInt()==data.limit());
        int size=data.getInt();
        check(size>0 && size<=2*1024*1024 && data.getInt()==0x4e4f534a && size<=data.remaining()-8);
        byte[] json=new byte[size]; data.get(json);
        root=new JSONObject(new String(json,java.nio.charset.StandardCharsets.UTF_8));
        size=data.getInt();
        check(data.getInt()==0x004e4942 && size>0 && size==data.remaining());
        JSONObject buf=root.getJSONArray("buffers").getJSONObject(0);
        check(!buf.has("uri") && buf.getInt("byteLength")<=size);
        bin=data.slice().order(ByteOrder.LITTLE_ENDIAN);
        bin.limit(buf.getInt("byteLength"));
        nodes=root.getJSONArray("nodes");
        JSONObject ext=root.optJSONObject("extensions");
        if (ext!=null) {
            JSONObject vrm=ext.optJSONObject("VRMC_vrm");
            JSONObject body=vrm==null?null:vrm.optJSONObject("humanoid");
            JSONObject roles=body==null?null:body.optJSONObject("humanBones");
            if (roles!=null) for (Iterator<String> it=roles.keys();it.hasNext();) {
                String role=it.next();
                int joint=StudioRig.bone(role);
                if (joint>=0) humanoid.put(roles.getJSONObject(role).getInt("node"),joint);
            }
        }
        JSONArray roots=root.getJSONArray("scenes").getJSONObject(root.optInt("scene",0)).getJSONArray("nodes");
        for (int i=0;i<roots.length();i++) visit(roots.getInt(i),new float[]{1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1},0);
    }

    StudioRig build() throws Exception {
        StudioRig rig=new StudioRig(n,count);
        for (Part part:parts) part.write(rig);
        rig.fit();
        for (Map.Entry<Integer,int[]> entry:skins.entrySet()) {
            JSONArray ids=root.getJSONArray("skins").getJSONObject(entry.getKey()).getJSONArray("joints");
            Map<Integer,Integer> slots=new HashMap<>();
            for (int i=0;i<ids.length();i++) slots.put(ids.getInt(i),i);
            int[] links=new int[ids.length()];
            for (int i=0;i<links.length;i++) {
                int parent=parents.getOrDefault(ids.getInt(i),-1);
                while (parent>=0 && !slots.containsKey(parent)) parent=parents.getOrDefault(parent,-1);
                links[i]=slots.getOrDefault(parent,-1);
            }
            jointParents.put(entry.getValue(),links);
        }
        // Learn numeric bone IDs from all primitives sharing this skin before
        // assigning any of them. A cape alone is a poor guide to the torso.
        for (Part part:infer) part.write(rig);
        for (Part part:apply) part.write(rig);
        rig.smoothSkin();
        return rig;
    }

    private final class Attr {
        final int offset,stride,width,type,length;
        Attr(int id,int dims) throws Exception {
            JSONObject a=root.getJSONArray("accessors").getJSONObject(id);
            JSONObject v=root.getJSONArray("bufferViews").getJSONObject(a.getInt("bufferView"));
            check(!a.has("sparse") && v.getInt("buffer")==0 && a.getString("type").equals(dims==1?"SCALAR":"VEC"+dims));
            type=a.getInt("componentType"); length=a.getInt("count");
            check(type==5121 || type==5123 || type==5125 || type==5126);
            width=type==5121?1:type==5123?2:4;
            stride=v.optInt("byteStride",width*dims);
            int start=v.optInt("byteOffset",0),skip=a.optInt("byteOffset",0),bytes=v.getInt("byteLength");
            check(length>0 && length<=3600000 && stride>=width*dims && stride<=252 && start>=0 && skip>=0 &&
                (long)start+bytes<=bin.limit() && skip+(long)(length-1)*stride+width*dims<=bytes);
            offset=start+skip;
        }
        int index(int i,int k) {
            int p=offset+i*stride+k*width;
            return width==1?bin.get(p)&255:width==2?bin.getShort(p)&65535:bin.getInt(p);
        }
        float value(int i,int k) {
            return type==5126?bin.getFloat(offset+i*stride+k*4):index(i,k)/(width==1?255f:65535f);
        }
    }

    private void visit(int id,float[] parent,int depth) throws Exception {
        check(depth<64 && visited.size()<2048 && visited.add(id));
        JSONObject node=nodes.getJSONObject(id);
        float[] world=transform(parent,node);
        if (node.has("mesh")) {
            JSONArray list=root.getJSONArray("meshes").getJSONObject(node.getInt("mesh")).getJSONArray("primitives");
            int[] map=null;
            if (node.has("skin")) {
                JSONArray bones=root.getJSONArray("skins").getJSONObject(node.getInt("skin")).getJSONArray("joints");
                check(bones.length()<=512);
                int skin=node.getInt("skin");
                map=skins.get(skin);
                if (map==null) {
                    map=new int[bones.length()];
                    for (int i=0;i<map.length;i++) {
                        int nodeId=bones.getInt(i);
                        Integer role=humanoid.get(nodeId);
                        map[i]=role!=null?role:StudioRig.bone(nodes.getJSONObject(nodeId).optString("name"));
                    }
                    skins.put(skin,map);
                }
            }
            for (int i=0;i<list.length();i++) add(list.getJSONObject(i),world,map);
        }
        JSONArray children=node.optJSONArray("children");
        if (children!=null) for (int i=0;i<children.length();i++) {
            int child=children.getInt(i);
            parents.put(child,id);
            visit(child,world,depth+1);
        }
    }

    // A negative entry redirects a vertex to the first sample in its cell.
    // The bounded grid avoids a per-vertex HashMap on low-memory phones.
    private int[] cluster(Attr pos) throws Exception {
        float[] lo={1e8f,1e8f,1e8f},hi={-1e8f,-1e8f,-1e8f};
        for (int i=0;i<pos.length;i++) for (int k=0;k<3;k++) {
            float v=pos.value(i,k); check(Math.abs(v)<1e8f);
            lo[k]=Math.min(lo[k],v); hi[k]=Math.max(hi[k],v);
        }
        float span=Math.max(hi[0]-lo[0],Math.max(hi[1]-lo[1],hi[2]-lo[2]));
        check(span>1e-7f);
        int[] table=new int[1<<18], keys=new int[table.length], result=new int[pos.length];
        for (int detail=160;detail>=20;detail/=2) {
            Arrays.fill(table,0); Arrays.fill(result,0);
            int cells=0;
            for (int i=0;i<pos.length;i++) {
                int key=0;
                for (int k=0;k<3;k++) key=(key<<8)|(int)((pos.value(i,k)-lo[k])*detail/span);
                int slot=(key*0x9e3779b9)>>>14;
                while (table[slot]!=0 && keys[slot]!=key) slot=(slot+1)&(table.length-1);
                if (table[slot]==0) {
                    if (++cells>48000) break;
                    keys[slot]=key; table[slot]=i+1;
                } else result[i]=-table[slot];
            }
            if (cells<=48000) return result;
        }
        throw new java.io.IOException("Mesh exceeds preview budget");
    }

    // Only embedded base colour maps; cap encoded bytes as well as GPU slots.
    private int texture(JSONObject p,StudioRig rig) throws Exception {
        if (!p.has("material")) return -1;
        JSONObject mat=root.getJSONArray("materials").getJSONObject(p.getInt("material"));
        JSONObject pbr=mat.optJSONObject("pbrMetallicRoughness");
        JSONObject tex=pbr==null?null:pbr.optJSONObject("baseColorTexture");
        if (tex==null || tex.optInt("texCoord",0)!=0) return -1;
        int id=root.getJSONArray("textures").getJSONObject(tex.getInt("index")).optInt("source",-1);
        if (id<0) return -1;
        Integer cached=images.get(id);
        if (cached!=null) return cached;
        JSONObject img=root.getJSONArray("images").getJSONObject(id);
        if (!img.has("bufferView") || images.size()>=8) return -1;
        JSONObject v=root.getJSONArray("bufferViews").getJSONObject(img.getInt("bufferView"));
        int at=v.optInt("byteOffset",0), len=v.getInt("byteLength");
        check(v.getInt("buffer")==0 && at>=0 && len>0 && (long)at+len<=bin.limit());
        if (len>6*1024*1024-imageBytes) return -1;
        byte[] bytes=new byte[len];
        ByteBuffer src=bin.duplicate(); src.position(at); src.get(bytes);
        int slot=rig.images.size(); rig.images.add(bytes); images.put(id,slot); imageBytes+=len;
        return slot;
    }

    private final Map<int[],float[]> votes=new IdentityHashMap<>();

    private void add(JSONObject p,float[] m,int[] map) throws Exception {
        check(parts.size()<512 && p.optInt("mode",4)==4);
        JSONObject attrs=p.getJSONObject("attributes");
        Attr pos=new Attr(attrs.getInt("POSITION"),3);
        Attr idx=p.has("indices")?new Attr(p.getInt("indices"),1):null;
        int base=n,first=count,len=idx==null?pos.length:idx.length;
        rawCount+=len; rawVertices+=pos.length;
        check(pos.type==5126 && (idx==null || idx.type!=5126) && rawVertices<=800000 && rawCount<=3600000 && len%3==0);
        // Cluster before allocating the output, directly from the mapped GLB.
        int[] remap=pos.length>60000 || len>360000 ? cluster(pos) : new int[pos.length];
        int[] order=new int[Math.min(len,600000-first)];
        int[] source=new int[Math.min(pos.length,150000-base)];
        int[] tri=new int[3];
        for (int i=0;i<len;i+=3) {
            for (int k=0;k<3;k++) {
                int v=idx==null?i+k:idx.index(i+k,0);
                check(v>=0 && v<pos.length);
                tri[k]=remap[v]<0 ? -remap[v]-1 : v;
            }
            if (tri[0]==tri[1] || tri[1]==tri[2] || tri[0]==tri[2]) continue;
            check(count<=599997);
            for (int v:tri) {
                if (remap[v]==0) {
                    check(n<150000);
                    source[n-base]=v; remap[v]=++n;
                }
                order[count++-first]=remap[v]-1;
            }
        }
        int used=n-base, kept=count-first;
        boolean skinned=map!=null && attrs.has("JOINTS_0") && attrs.has("WEIGHTS_0");
        Attr j=skinned?new Attr(attrs.getInt("JOINTS_0"),4):null;
        Attr w=skinned?new Attr(attrs.getInt("WEIGHTS_0"),4):null;
        if (skinned) check(j.length==pos.length && w.length==pos.length && j.width<=2 && w.type!=5125);
        Attr uv=attrs.has("TEXCOORD_0")?new Attr(attrs.getInt("TEXCOORD_0"),2):null;
        if (uv!=null) check(uv.length==pos.length && uv.type!=5125);
        parts.add(rig -> {
            int slot=uv==null?-1:texture(p,rig);
            if (slot>=0 && rig.uv==null) rig.uv=new float[2*n];
            rig.batches.add(new int[]{first,kept,slot});
            float[] material={1,1,1,1,0,.65f};
            if (p.has("material")) {
                JSONObject pbr=root.getJSONArray("materials").getJSONObject(p.getInt("material")).optJSONObject("pbrMetallicRoughness");
                if (pbr!=null) {
                    JSONArray color=pbr.optJSONArray("baseColorFactor");
                    if (color!=null) for (int k=0;k<4;k++) material[k]=(float)color.getDouble(k);
                    material[4]=(float)pbr.optDouble("metallicFactor",1);
                    material[5]=(float)pbr.optDouble("roughnessFactor",1);
                }
            }
            for (float value:material) check(value>=0 && value<=1);
            rig.materials.add(material);
            System.arraycopy(order,0,rig.indices,first,kept);
            for (int local=0;local<used;local++) {
                int i=source[local];
                int dst=(base+local)*6;
                float x=pos.value(i,0),y=pos.value(i,1),z=pos.value(i,2);
                for (int k=0;k<3;k++) rig.vertices[dst+k]=m[k]*x+m[k+4]*y+m[k+8]*z+m[k+12];
                if (slot>=0) for (int k=0;k<2;k++) {
                    float coord=uv.value(i,k); check(Float.isFinite(coord));
                    rig.uv[(base+local)*2+k]=coord;
                }
            }
        });
        if (!skinned) return;
        float[] scores=votes.computeIfAbsent(map,key->new float[key.length*15]);
        infer.add(rig->{
            for (int local=0;local<used;local++) {
                int i=source[local], dst=(base+local)*6;
                float blend=rig.vertices[dst+5];
                for (int k=0;k<4;k++) {
                    int joint=j.index(i,k);
                    float weight=w.value(i,k);
                    check(weight>=0 && weight<=1 && joint<map.length);
                    if (map[joint]>=0 || weight==0) continue;
                    scores[joint*15+(int)rig.vertices[dst+3]]+=weight*blend;
                    scores[joint*15+(int)rig.vertices[dst+4]]+=weight*(1-blend);
                }
            }
        });
        apply.add(rig->{
            int[] resolved=map.clone();
            int[] links=jointParents.get(map);
            for (int joint=0;joint<map.length;joint++) if (map[joint]<0) {
                // Follow the authored skeleton for secondary chains (hair,
                // fingers, straps), not the geometric region they hang over.
                int ancestor=links[joint];
                while (ancestor>=0 && map[ancestor]<0) ancestor=links[ancestor];
                if (ancestor>=0 && map[ancestor]!=0) {
                    resolved[joint]=map[ancestor];
                    continue;
                }
                float total=0,best=0; int winner=-1;
                for (int k=0;k<15;k++) {
                    float score=scores[joint*15+k]; total+=score;
                    if (score>best) { best=score; winner=k; }
                }
                if (total>=2 && best>=total*.6f) resolved[joint]=winner;
                else if (ancestor>=0) resolved[joint]=map[ancestor];
            }
            // Numeric rigs: inherit only after all confident votes are in.
            for (int joint=0;joint<map.length;joint++) if (resolved[joint]<0) {
                int ancestor=links[joint];
                while (ancestor>=0 && resolved[ancestor]<0) ancestor=links[ancestor];
                if (ancestor>=0) resolved[joint]=resolved[ancestor];
            }
            float[] weights=new float[15];
            for (int local=0;local<used;local++) {
                int i=source[local],dst=(base+local)*6;
                Arrays.fill(weights,0);
                boolean guessed=false;
                for (int k=0;k<4;k++) {
                    int joint=j.index(i,k), bone=resolved[joint];
                    float weight=w.value(i,k);
                    if (bone<0 || weight==0) continue;
                    guessed|=map[joint]<0;
                    weights[bone]+=weight;
                }
                int a=0,b=1;
                if (weights[b]>weights[a]) { a=1; b=0; }
                for (int k=2;k<15;k++) {
                    if (weights[k]>weights[a]) { b=a; a=k; }
                    else if (weights[k]>weights[b]) b=k;
                }
                float sum=weights[a]+weights[b];
                if (sum<.5f || (guessed && sum<.65f)) continue;
                rig.blend(dst,a,b,weights[a]/sum);
                if (!guessed) rig.authored.set(dst/6);
                rig.mapped++;
                if (guessed) rig.inferred++;
            }
        });
    }

    private static float[] transform(float[] parent,JSONObject node) throws Exception {
        float[] m=new float[16], result=new float[16];
        if (node.has("matrix")) {
            for (int i=0;i<16;i++) m[i]=(float)node.getJSONArray("matrix").getDouble(i);
        } else {
            JSONArray r=node.optJSONArray("rotation"),s=node.optJSONArray("scale"),t=node.optJSONArray("translation");
            float x=0,y=0,z=0,w=1;
            if (r!=null) { x=(float)r.getDouble(0); y=(float)r.getDouble(1); z=(float)r.getDouble(2); w=(float)r.getDouble(3); }
            m[0]=1-2*(y*y+z*z); m[1]=2*(x*y+w*z); m[2]=2*(x*z-w*y);
            m[4]=2*(x*y-w*z); m[5]=1-2*(x*x+z*z); m[6]=2*(y*z+w*x);
            m[8]=2*(x*z+w*y); m[9]=2*(y*z-w*x); m[10]=1-2*(x*x+y*y); m[15]=1;
            for (int i=0;i<3;i++) {
                if (s!=null) for (int k=0;k<3;k++) m[i*4+k]*=(float)s.getDouble(i);
                if (t!=null) m[12+i]=(float)t.getDouble(i);
            }
        }
        for (int i=0;i<16;i++) for (int k=0;k<4;k++) result[i]+=parent[i%4+4*k]*m[i/4*4+k];
        return result;
    }
}
