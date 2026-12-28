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

    // Cluster by bind position and dominant joint. Smaller grids are used only
    // if the strips would exceed the original resource's byte budget.
    private static int[] simplify(StudioRig r,int grid) {
        int[] cells=new int[1<<16], keys=new int[cells.length], remap=new int[r.vertices.length/6];
        int used=0;
        for (int i=0;i<remap.length;i++) {
            int p=i*6;
            int key=joint(r,p);
            for (int k=0;k<3;k++) key=key*512+Math.round(r.vertices[p+k]*grid);
            int slot=(key*0x9e3779b9)>>>16;
            while (cells[slot]!=0 && keys[slot]!=key) slot=(slot+1)&65535;
            if (cells[slot]==0) {
                if (++used>11000) return null;
                keys[slot]=key; cells[slot]=i+1;
            }
            remap[i]=cells[slot]-1;
        }
        return remap;
    }

    private static int joint(StudioRig r,int p) {
        return (int)r.vertices[p+(r.vertices[p+5]>=.5f?3:4)];
    }

    private static void vertex(ByteBuffer out,StudioRig r,int id,ByteBuffer mdl,float[] uv) throws IOException {
        int p=id*6, j=joint(r,p), bone=BONES[j], m=0xe0+bone*64;
        float x=r.vertices[p]*840, y=-(.5f+r.vertices[p+1])*840, z=r.vertices[p+2]*840;
        // Bring horizontal T-pose arms down to the native relaxed bind pose.
        if (j>=3 && j<=8) {
            float side=j<6?1:-1;
            float along=side*x-88, down=y+680;
            x=side*(77+.39f*along-.92f*down); y=-683+.92f*along+.39f*down;
        }
        x-=mdl.getFloat(m+48); y-=mdl.getFloat(m+52); z-=mdl.getFloat(m+56);
        for (int k=0;k<3;k++) {
            int row=m+k*16;
            float local=x*mdl.getFloat(row)+y*mdl.getFloat(row+4)+z*mdl.getFloat(row+8);
            check(Math.abs(local)<2500); out.putFloat(local);
        }
        out.putFloat(1).putLong(0).putInt(j*0x01010101);
        out.putFloat(0).putFloat(0).putFloat(1);
        out.putFloat(uv[id*2]).putFloat(uv[id*2+1]);
    }

    private static ByteBuffer build(StudioRig r,ByteBuffer mdl,float[] uv,int budget,int grid) throws IOException {
        int[] remap=simplify(r,grid);
        if (remap==null) return null;
        ByteBuffer out=bytes(budget);
        int[] local=new int[remap.length], ids=new int[1200], strip=new int[3000];
        int parts=0;
        for (int i=0;i<r.indices.length;) {
            int nv=0,ni=0;
            while (i<r.indices.length && nv<=1197 && ni<=2994) {
                int a=remap[r.indices[i++]],b=remap[r.indices[i++]],c=remap[r.indices[i++]];
                if (a==b || b==c || c==a) continue;
                if (local[a]==0) { ids[nv]=a; local[a]=++nv; }
                if (local[b]==0) { ids[nv]=b; local[b]=++nv; }
                if (local[c]==0) { ids[nv]=c; local[c]=++nv; }
                // Degenerate ends isolate triangles without changing strip parity.
                strip[ni++]=local[a]-1; strip[ni++]=local[a]-1; strip[ni++]=local[b]-1;
                strip[ni++]=local[c]-1; strip[ni++]=local[c]-1; strip[ni++]=local[c]-1;
            }
            if (ni==0) break;
            int start=out.position(), index=HEADER+48*nv, size=(index+4*ni+15)&~15;
            if (size>out.remaining() || ++parts>55) return null;
            out.put(mdl.array(),START,160);
            int[] fields={size,0,HEADER,size/16-12,ni,0,160,15,160,0,190,840,900,1,190,192,HEADER,nv,index,ni};
            for (int k=0;k<fields.length;k++) out.putInt(start+k*4,fields[k]);
            for (int bone:BONES) out.putShort((short)bone);
            out.putShort((short)0); out.put(mdl.array(),START+0xb0,16);
            for (int k=0;k<nv;k++) { vertex(out,r,ids[k],mdl,uv); local[ids[k]]=0; }
            for (int k=0;k<ni;k++) out.putInt(strip[k]);
            out.position(start+size);
        }
        if (parts==0) return null;
        out.limit(out.position()); out.position(0);
        mdl.putInt(0x80,parts); mdl.putInt(0x88,0);
        return out;
    }

    static void write(File archive,StudioRig r,float[] uv,int[] pixels,OutputStream stream) throws IOException {
        try (RandomAccessFile f=new RandomAccessFile(archive,"r")) {
            ByteBuffer dir=read(f,0,1280);
            check(dir.getInt(0)==0x20030507 && dir.getInt(4)==77 && f.length()==164846492);
            DataOutputStream out=new DataOutputStream(stream);
            out.writeInt(0x53484d31);
            for (int entry:new int[]{47,51}) {
                int at=dir.getInt(16+entry*16), size=dir.getInt(24+entry*16);
                ByteBuffer mdl=read(f,at,START+HEADER);
                int tex=mdl.getInt(12);
                check(mdl.getInt(0x60)==0xffff0003 && mdl.getInt(0x6c)==73 && mdl.getInt(0x80)==55 &&
                      mdl.getInt(0x84)==START-96 && tex==size-0x440200 && mdl.getInt(START+16*4)==192);
                ByteBuffer image=read(f,at+tex+32,96);
                check(image.getInt(8)==0x02000200 && image.getInt(16)==1048576);
                ByteBuffer body=null;
                for (int grid:new int[]{128,96,72,56,44,32,24,16}) {
                    body=build(r,mdl,uv,tex-START,grid);
                    if (body!=null) break;
                }
                check(body!=null);
                out.writeInt(at); out.writeInt(size); out.writeInt(mdl.getInt(0x80)); out.writeInt(body.limit());
                out.write(body.array(),0,body.limit());
            }
            ByteBuffer image=bytes(512*512*4);
            for (int pixel:pixels) image.putInt(pixel|0xff000000);
            out.write(image.array());
        }
    }
}
