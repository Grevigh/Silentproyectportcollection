package com.shcollection.port;

import java.io.*;
import java.nio.*;
import java.util.Arrays;
import static com.shcollection.port.StudioRig.check;

// SH2 Xbox hll_jms: 7311 vertices and 18251 16-bit strip indices.
// Keep the imported positions in model space until the disc bind pose is known.
final class StudioJames {
    static void write(StudioRig rig,float[] uv,int[] pixels,OutputStream out) throws IOException {
        int[] ids=new int[7311], strip=new int[18251], local=new int[rig.vertices.length/6];
        for (int grid:new int[]{96,72,56,48,40,36,32,28,24,20,16,12,8}) {
            int[] cells=StudioRig.simplify(rig,grid,false);
            if (cells==null) continue;
            Arrays.fill(local,0);
            int nv=0,ni=0;
            boolean full=false;
            for (int i=0;i<rig.indices.length;i+=3) {
                int a=cells[rig.indices[i]],b=cells[rig.indices[i+1]],c=cells[rig.indices[i+2]];
                if (a==b || b==c || a==c) continue;
                if (nv>ids.length-3 || ni>strip.length-6) { full=true; break; }
                if (local[a]==0) { ids[nv]=a; local[a]=++nv; }
                if (local[b]==0) { ids[nv]=b; local[b]=++nv; }
                if (local[c]==0) { ids[nv]=c; local[c]=++nv; }
                strip[ni++]=local[a]-1; strip[ni++]=local[a]-1; strip[ni++]=local[b]-1;
                strip[ni++]=local[c]-1; strip[ni++]=local[c]-1; strip[ni++]=local[c]-1;
            }
            if (full || ni==0) continue;
            ByteBuffer data=ByteBuffer.allocate(12+nv*24+ni*2+512*512*4).order(ByteOrder.LITTLE_ENDIAN);
            data.putInt(0x314d534a).putInt(nv).putInt(ni);
            for (int k=0;k<nv;k++) {
                int id=ids[k], p=id*6;
                for (int axis=0;axis<3;axis++) data.putFloat(rig.vertices[p+axis]);
                data.putInt(StudioRig.jointForVertex(rig,p)).putFloat(uv[id*2]).putFloat(uv[id*2+1]);
            }
            for (int k=0;k<ni;k++) data.putShort((short)strip[k]);
            for (int pixel:pixels) data.putInt(pixel|0xff000000);
            check(!data.hasRemaining()); out.write(data.array()); return;
        }
        throw new IOException("James mesh exceeds the Xbox model budget");
    }
}
