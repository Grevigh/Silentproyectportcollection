package com.shcollection.port;

import java.io.*;
import java.util.Arrays;

// Keep source geometry immutable. Only the two influences and joint pivots are editable.
final class StudioEdit {
    final StudioRig rig;
    private final float[] original;
    private float[] undo;

    StudioEdit(StudioRig r) { rig=r; original=snapshot(); }

    private float[] snapshot() {
        float[] data=Arrays.copyOf(rig.joints,45+rig.vertices.length/2);
        for (int p=0;p<rig.vertices.length;p+=6) System.arraycopy(rig.vertices,p+3,data,45+p/2,3);
        return data;
    }

    private void restore(float[] data) {
        System.arraycopy(data,0,rig.joints,0,45);
        for (int p=0;p<rig.vertices.length;p+=6) System.arraycopy(data,45+p/2,rig.vertices,p+3,3);
    }

    void begin() { undo=snapshot(); }
    void undo() { if (undo!=null) { restore(undo); undo=null; } }
    void reset() { begin(); restore(original); }

    // Refit the transition between parent and child as the pivot moves.
    // The game's own skeleton stays intact; only the resulting skin is exported.
    void move(int bone,int axis,float x,float y) {
        int j=bone*3;
        rig.joints[j+axis]=Math.max(-.85f,Math.min(.85f,x));
        rig.joints[j+1]=Math.max(-.55f,Math.min(.55f,y));
        for (int p=0;p<rig.vertices.length;p+=6) {
            int q=45+p/2,a=(int)undo[q],b=(int)undo[q+1];
            if (a==b || (a!=bone && b!=bone)) continue;
            float delta=0,len=0;
            for (int k=0;k<3;k++) {
                float dir=undo[3*a+k]-undo[3*b+k];
                delta+=dir*(rig.joints[j+k]-undo[j+k]); len+=dir*dir;
            }
            if (len<.00001f) continue;
            float weight=undo[q+2];
            float shift=delta/(float)Math.sqrt(len)/.09f;
            if (weight>0 && weight<1) rig.blend(p,a,b,weight-shift);
        }
    }

    // Orthographic circular brush. Optional through-paint for clothing layers.
    int paint(int bone,int partner,int axis,float sign,float x,float y,float radius,float target,boolean through) {
        float[] v=rig.vertices;
        int depth=2-axis, changed=0;
        float front=-Float.MAX_VALUE;
        if (!through) for (int p=0;p<v.length;p+=6) {
            float dx=v[p+axis]-x,dy=v[p+1]-y;
            if (dx*dx+dy*dy<=radius*radius) front=Math.max(front,sign*v[p+depth]);
        }
        for (int p=0;p<v.length;p+=6) {
            float dx=v[p+axis]-x,dy=v[p+1]-y;
            if (dx*dx+dy*dy>radius*radius || (!through && sign*v[p+depth]<front-Math.max(.015f,radius))) continue;
            int a=(int)v[p+3], b=(int)v[p+4];
            if (partner<0 && target==0 && a!=bone && b!=bone) continue;
            int other=a==bone?b:b==bone?a:StudioRig.jointForVertex(rig,p);
            if (partner>=0 && partner!=bone) other=partner;
            if (other==bone) other=bone==0?1:StudioRig.PARENT[bone];
            rig.blend(p,bone,other,target); changed++;
        }
        return changed;
    }

    // A sidecar belongs to this exact import, never just the vertex count.
    void save(File file,long fingerprint) throws IOException {
        File tmp=File.createTempFile("weights-",".tmp",file.getParentFile());
        try {
            try (DataOutputStream out=new DataOutputStream(new BufferedOutputStream(new FileOutputStream(tmp)))) {
                out.writeInt(0x52454431); out.writeLong(fingerprint);
                for (float value:snapshot()) out.writeFloat(value);
            }
            if (!tmp.renameTo(file)) throw new IOException();
        } finally { tmp.delete(); }
    }

    boolean load(File file,long fingerprint) {
        if (file.length()!=12L+4L*original.length) return false;
        try (DataInputStream in=new DataInputStream(new BufferedInputStream(new FileInputStream(file)))) {
            if (in.readInt()!=0x52454431 || in.readLong()!=fingerprint) return false;
            float[] data=new float[original.length];
            for (int i=0;i<data.length;i++) {
                float f=data[i]=in.readFloat();
                if (i<45?!(Math.abs(f)<=1):i%3==2?!(f>=0 && f<=1):!(f>=0 && f<15 && f==(int)f)) return false;
            }
            restore(data); return true;
        } catch (IOException e) { return false; }
    }
}
