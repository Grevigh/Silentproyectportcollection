package com.shcollection.port;

import java.io.*;
import java.nio.*;

import static com.shcollection.port.StudioRig.check;

// SH3 PC: build bounded replacement ranges for the default player MDLs.
// The archive is opened read-only. Keep its skeleton, animation and texture tables.
final class StudioHeather {
    private static final int[] BONES={1,4,9,32,36,41,26,34,39,5,14,27,3,10,21};
    private static final int START=0x178b0, HEADER=0xd0;
    private static ByteBuffer bytes(int size) { return ByteBuffer.allocate(size).order(ByteOrder.LITTLE_ENDIAN); }
    private static ByteBuffer read(RandomAccessFile f,int at,int size) throws IOException {
        ByteBuffer b=bytes(size); f.seek(at); f.readFully(b.array()); return b;
    }

    static final int[] WIDTH={512,512,512,256}, HEIGHT={512,512,1024,256};
    static final String[] MAPS={"Face & hood","White vest","Skirt & boots","Hair"};
    // Slot 1 remains the default vest. Extra slots use the same second map
    // in the other PC costumes, each present twice in the retail archive.
    static final int[] OUTFITS={48,49,50,55,56,57,58,59,60,62,64,66,73};
    static final String[] LABELS={"Bloody vest","Red shirt","Transform","Dragon","Green shirt","Yellow shirt",
            "Purple shirt","White print","Patterned top","White shirt","Dark shirt","SH3 shirt","Orange shirt"};
    static int map(int slot) { return slot<4?slot:1; }
    static String label(int slot) { return slot<4?MAPS[slot]:OUTFITS[slot-4]+" · "+LABELS[slot-4]; }
    static int entry(int slot) { return slot<4?47:OUTFITS[slot-4]; }
    static final int ARCHIVE_SIZE=164846492;
    private static final int[] TEXTURE={0x80,0x100100,0x200180,0x400200};

    static byte[] original(File archive,int slot) throws IOException {
        try (RandomAccessFile f=new RandomAccessFile(archive,"r")) {
            ByteBuffer dir=read(f,0,1280);
            check(dir.getInt(0)==0x20030507 && dir.getInt(4)==77 && f.length()==ARCHIVE_SIZE);
            int entry=entry(slot);
            slot=map(slot);
            int w=WIDTH[slot], h=HEIGHT[slot], length=w*h*4;
            int at=dir.getInt(16+entry*16), size=dir.getInt(24+entry*16);
            check(at>=1280 && size>=0x440200 && (long)at+size<=f.length() && read(f,at+12,4).getInt()==size-0x440200);
            int offset=at+size-0x440200+TEXTURE[slot], header=slot==0?96:128;
            ByteBuffer info=read(f,offset-header,32);
            check(info.getInt(8)==(w | h<<16) && info.getInt(16)==length && info.getInt(20)==length+header);
            return read(f,offset,length).array();
        }
    }

    // Only accept drop-in PC archives with the retail directory layout.
    static void installArchive(File original,InputStream source,File target) throws IOException {
        File tmp=File.createTempFile("chrpl-",".tmp",target.getParentFile());
        try {
            try (FileOutputStream out=new FileOutputStream(tmp)) {
                check(StudioPackage.copy(new BufferedInputStream(source),out,ARCHIVE_SIZE)==ARCHIVE_SIZE);
            }
            try (RandomAccessFile retail=new RandomAccessFile(original,"r"); RandomAccessFile mod=new RandomAccessFile(tmp,"r")) {
                int directory=16+77*16;
                ByteBuffer header=read(retail,0,directory);
                check(retail.length()==ARCHIVE_SIZE && header.getInt(0)==0x20030507 && header.getInt(4)==77);
                check(header.equals(read(mod,0,directory)));
            }
            check(!Thread.currentThread().isInterrupted() && tmp.renameTo(target));
        } finally { tmp.delete(); }
    }

    // Area-weighted surface normals in GLB space. Accumulate before reducing
    // the mesh so fine features still influence the lighting of retained points.
    private static float[] normals(StudioRig r) {
        float[] n=new float[r.vertices.length/2], v=r.vertices;
        for (int i=0;i<r.indices.length;i+=3) {
            int a=r.indices[i]*6,b=r.indices[i+1]*6,c=r.indices[i+2]*6;
            float x=v[b]-v[a],y=v[b+1]-v[a+1],z=v[b+2]-v[a+2];
            float u=v[c]-v[a],w=v[c+1]-v[a+1],t=v[c+2]-v[a+2];
            for (int k=i;k<i+3;k++) {
                int p=r.indices[k]*3;
                n[p]+=y*t-z*w; n[p+1]+=z*u-x*t; n[p+2]+=x*w-y*u;
            }
        }
        return n;
    }

    // SH3 stores the second transform as a bind-space pair, not another raw
    // bone. Each part has room for 15 palette entries including these pairs.
    // Decide each vertex once for both the dry run and the two variants.
    // Reusing a vertex in another strip must never change its skinning.
    private static final class Skin {
        final int[] bone, pair;
        final float[] weight;
        final int[] table=new int[91];
        Skin(StudioRig r,ByteBuffer mdl) throws IOException {
            int n=r.vertices.length/6;
            bone=new int[n]; pair=new int[n]; weight=new float[n];
            for (int i=0;i<table.length;i++) table[i]=mdl.getShort(0x1370+2*i)&0xffff;
            for (int id=0;id<n;id++) {
                int p=id*6;
                bone[id]=BONES[StudioRig.jointForVertex(r,p)]; pair[id]=-1; weight[id]=1;
                float w=r.vertices[p+5];
                int a=(int)r.vertices[p+3], b=(int)r.vertices[p+4];
                if (a==b || w<=.001f || w>=.999f) continue;
                if (a>b) { int tmp=a; a=b; b=tmp; w=1-w; }
                int from=BONES[a], to=BONES[b];
                // Helpers between template endpoints in Heather's bind pose.
                if (a==0 && b==1) from=2;
                if (a==0 && (b==3 || b==6)) from=4;
                if (a==1 && b==2) from=6;
                if (a==4 && b==5) from=38;
                if (a==7 && b==8) from=37;
                if (a==9 && b==10) from=8;
                if (a==12 && b==13) from=7;
                if (a==9 && b==12) { from=3; to=5; w=1-w; }
                for (int i=0;i<table.length;i++) if (table[i]==(from | to<<8)) {
                    check(i<64); // template pairs fit the strip mask
                    bone[id]=from; pair[id]=i; weight[id]=w;
                    break;
                }
            }
        }
        long pairBit(int id) { return pair[id]<0?0:1L<<pair[id]; }
    }

    private static final class Palette {
        final int[] bones=new int[15], pairs=new int[15], primary=new int[1200], secondary=new int[1200];
        final float[] weights=new float[1200];
        int nb,np;
        private int find(int[] list,int count,int value) {
            for (int i=0;i<count;i++) if (list[i]==value) return i;
            list[count]=value; return count;
        }
        void fit(Skin skin,int[] ids,int count) {
            nb=np=0;
            for (int k=0;k<count;k++) {
                int id=ids[k];
                primary[k]=find(bones,nb,skin.bone[id]);
                if (primary[k]==nb) nb++;
                secondary[k]=skin.pair[id]<0?-1:find(pairs,np,skin.pair[id]);
                if (secondary[k]==np) np++;
                weights[k]=skin.weight[id];
            }
        }
    }

    private static void vertex(ByteBuffer out,StudioRig r,int id,ByteBuffer mdl,float[] uv,float[] normals,Palette pal,int k0) throws IOException {
        int p=id*6, slot=pal.primary[k0], m=0xe0+pal.bones[slot]*64;
        float x=r.vertices[p]*840, y=-(.5f+r.vertices[p+1])*840, z=r.vertices[p+2]*840;
        float nx=normals[id*3],ny=-normals[id*3+1],nz=normals[id*3+2];
        // Blend the T-pose correction too. A hard switch at 50% pulls
        // adjacent shoulder vertices apart even before animation starts.
        int a=(int)r.vertices[p+3], b=(int)r.vertices[p+4];
        float arm=(a>=3 && a<=8?r.vertices[p+5]:0)+(b>=3 && b<=8?1-r.vertices[p+5]:0);
        if (arm>0) {
            int limb=a>=3 && a<=8?a:b;
            float side=limb<6?1:-1;
            float along=side*x-88, down=y+680;
            float rx=.39f*nx-side*.92f*ny;
            ny+=arm*(side*.92f*nx+.39f*ny-ny); nx+=arm*(rx-nx);
            x+=arm*(side*(77+.39f*along-.92f*down)-x);
            y+=arm*(-683+.92f*along+.39f*down-y);
        }
        x-=mdl.getFloat(m+48); y-=mdl.getFloat(m+52); z-=mdl.getFloat(m+56);
        for (int k=0;k<3;k++) {
            int row=m+k*16;
            float local=x*mdl.getFloat(row)+y*mdl.getFloat(row+4)+z*mdl.getFloat(row+8);
            check(Math.abs(local)<2500); out.putFloat(local);
        }
        int second=pal.secondary[k0]<0?slot:pal.nb+pal.secondary[k0];
        float weight=pal.weights[k0];
        out.putFloat(weight).putFloat(1-weight).putFloat(0).putInt(slot*0x01010001 | second<<8);
        float length=(float)Math.sqrt(nx*nx+ny*ny+nz*nz);
        if (length<1e-12f) { nx=ny=0; nz=length=1; }
        for (int k=0;k<3;k++) {
            int row=m+k*16;
            out.putFloat((nx*mdl.getFloat(row)+ny*mdl.getFloat(row+4)+nz*mdl.getFloat(row+8))/length);
        }
        out.putFloat(uv[id*2]).putFloat(uv[id*2+1]);
    }

    // A dry run counts the exact padded strip sizes without allocating a body
    // or converting any vertices. Both variants share topology, not bind poses.
    private static boolean build(StudioRig r,ByteBuffer mdl,float[] uv,float[] normals,int budget,int[] remap,Skin skin,ByteBuffer out) throws IOException {
        int[] local=new int[remap.length], ids=new int[1200], strip=new int[3000];
        Palette pal=out==null?null:new Palette();
        int parts=0, used=0;
        for (int i=0;i<r.indices.length;) {
            int nv=0,ni=0;
            long bones=0,pairs=0;
            while (i<r.indices.length && nv<=1197 && ni<=2994) {
                int a=remap[r.indices[i++]],b=remap[r.indices[i++]],c=remap[r.indices[i++]];
                if (a==b || b==c || c==a) continue;
                long addBones=bones | (1L<<skin.bone[a]) | (1L<<skin.bone[b]) | (1L<<skin.bone[c]);
                long addPairs=pairs | skin.pairBit(a) | skin.pairBit(b) | skin.pairBit(c);
                if (Long.bitCount(addBones)+Long.bitCount(addPairs)>15) { i-=3; break; }
                bones=addBones; pairs=addPairs;
                if (local[a]==0) { ids[nv]=a; local[a]=++nv; }
                if (local[b]==0) { ids[nv]=b; local[b]=++nv; }
                if (local[c]==0) { ids[nv]=c; local[c]=++nv; }
                // Repeat the previous endpoint and next start to isolate faces.
                // Five indices per face flip parity; swap the final pair on
                // alternating faces to keep the native strip winding stable.
                if (ni>0) { strip[ni]=strip[ni-1]; ni++; }
                boolean reverse=(ni&1)!=0;
                strip[ni++]=local[a]-1; strip[ni++]=local[a]-1;
                strip[ni++]=local[reverse?c:b]-1; strip[ni++]=local[reverse?b:c]-1;
            }
            if ((ni&1)!=0) { strip[ni]=strip[ni-1]; ni++; }
            if (ni==0) break;
            int start=used, index=HEADER+48*nv, size=(index+4*ni+15)&~15;
            used+=size;
            if (used>budget || ++parts>55) return false;
            if (out==null) {
                for (int k=0;k<nv;k++) local[ids[k]]=0;
                continue;
            }
            out.put(mdl.array(),START,160);
            pal.fit(skin,ids,nv);
            int[] fields={size,0,HEADER,size/16-12,ni,0,160,pal.nb,160,pal.np,160+2*pal.nb,840,900,1,190,192,HEADER,nv,index,ni};
            for (int k=0;k<fields.length;k++) out.putInt(start+k*4,fields[k]);
            for (int k=0;k<pal.nb;k++) out.putShort((short)pal.bones[k]);
            for (int k=0;k<pal.np;k++) out.putShort((short)pal.pairs[k]);
            out.position(start+190);
            out.putShort((short)0); out.put(mdl.array(),START+0xb0,16);
            for (int k=0;k<nv;k++) { vertex(out,r,ids[k],mdl,uv,normals,pal,k); local[ids[k]]=0; }
            for (int k=0;k<ni;k++) out.putInt(strip[k]);
            out.position(start+size);
        }
        if (parts==0) return false;
        if (out==null) return true;
        out.limit(out.position()); out.position(0);
        mdl.putInt(0x80,parts); mdl.putInt(0x88,0);
        return true;
    }

    static void write(File archive,StudioRig r,float[] uv,int[] pixels,OutputStream stream) throws IOException {
        try (RandomAccessFile f=new RandomAccessFile(archive,"r")) {
            ByteBuffer dir=read(f,0,1280);
            check(dir.getInt(0)==0x20030507 && dir.getInt(4)==77 && f.length()==164846492);
            DataOutputStream out=new DataOutputStream(stream);
            out.writeInt(0x53484d31);
            float[] normals=normals(r);
            int budget=0x501d50-0x440200-START;
            Skin skin=new Skin(r,read(f,0xf9299c,0x1370+182));
            int[] remap=null;
            for (int grid:new int[]{160,144,128,120,112,108,104,100,96,92,88,84,82,80,78,76,74,72,70,68,66,64,62,60,58,56,54,52,48,44,40,36,32,24,16}) {
                int[] candidate=StudioRig.simplify(r,grid,true);
                if (candidate!=null && build(r,null,uv,normals,budget,candidate,skin,null)) { remap=candidate; break; }
            }
            check(remap!=null);
            ByteBuffer body=bytes(budget);
            for (int entry:new int[]{47,51}) {
                int at=dir.getInt(16+entry*16), size=dir.getInt(24+entry*16);
                ByteBuffer mdl=read(f,at,START+HEADER);
                int tex=mdl.getInt(12);
                check(mdl.getInt(0x60)==0xffff0003 && mdl.getInt(0x6c)==73 && mdl.getInt(0x74)==91 && mdl.getInt(0x78)==0x1310 && mdl.getInt(0x80)==55 &&
                      mdl.getInt(0x84)==START-96 && tex==size-0x440200 && mdl.getInt(START+16*4)==192);
                ByteBuffer image=read(f,at+tex+32,96);
                check(image.getInt(8)==0x02000200 && image.getInt(16)==1048576);
                check(at==(entry==47?0xf9299c:0x239520c) && size==(entry==47?0x502070:0x501d50));
                body.clear();
                for (int i=0;i<skin.table.length;i++) check((mdl.getShort(0x1370+2*i)&0xffff)==skin.table[i]);
                check(build(r,mdl,uv,normals,budget,remap,skin,body));
                out.writeInt(at); out.writeInt(size); out.writeInt(mdl.getInt(0x80)); out.writeInt(body.limit());
                out.write(body.array(),0,body.limit());
            }
            ByteBuffer image=bytes(512*512*4);
            for (int pixel:pixels) image.putInt(pixel|0xff000000);
            out.write(image.array());
        }
    }
}
