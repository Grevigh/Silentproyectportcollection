package com.shcollection.port;

import java.io.*;
import java.util.Locale;

// Normalized XYZ + two joint indices and the first joint's weight.
final class StudioRig {
    static final int[] PARENT={0,0,1,1,3,4,1,6,7,0,9,10,0,12,13};
    final float[] joints=new float[45];
    final float[] vertices;
    final int[] indices;
    int mapped, inferred;
    final java.util.BitSet authored=new java.util.BitSet();
    // Preview-only data. Keep the existing native rig layout stable.
    float[] uv;
    final java.util.ArrayList<float[]> materials=new java.util.ArrayList<>();
    final java.util.ArrayList<byte[]> images=new java.util.ArrayList<>();
    final java.util.ArrayList<int[]> batches=new java.util.ArrayList<>();
    boolean longSkirt;

    static void check(boolean ok) throws IOException {
        if (!ok) throw new IOException("Invalid or unsupported GLB / preview limit exceeded");
    }

    StudioRig(int n,int count) throws IOException {
        check(n>=3 && n<=150000 && count>=3 && count<=600000 && count%3==0);
        vertices=new float[6*n]; indices=new int[count];
    }

    void save(DataOutputStream out) throws IOException {
        out.writeInt(0x52494701); out.writeInt(vertices.length/6); out.writeInt(indices.length); out.writeInt(mapped);
        for (float f:joints) out.writeFloat(f);
        for (float f:vertices) out.writeFloat(f);
        for (int i:indices) out.writeInt(i);
    }

    static StudioRig load(DataInputStream in) throws IOException {
        check(in.readInt()==0x52494701);
        StudioRig r=new StudioRig(in.readInt(),in.readInt());
        r.mapped=in.readInt();
        for (float[] a:new float[][]{r.joints,r.vertices}) for (int i=0;i<a.length;i++) check(Float.isFinite(a[i]=in.readFloat()));
        for (int i=0;i<r.vertices.length;i+=6) for (int k=i+3;k<=i+4;k++) check(r.vertices[k]>=0 && r.vertices[k]<15);
        for (int i=0;i<r.indices.length;i++) {
            int v=in.readInt(); check(v>=0 && v<r.vertices.length/6); r.indices[i]=v;
        }
        check(in.read()==-1);
        r.detectSkirt();
        r.fitLowerBody();
        return r;
    }

    void joint(int i,float x,float y) { joints[i*3]=x; joints[i*3+1]=y; }
    void blend(int i,int a,int b,float w) {
        vertices[i+3]=a; vertices[i+4]=b; vertices[i+5]=Math.max(0,Math.min(1,w));
    }

    // Fit a Y-up T-pose from height, arm span and average outer-arm elevation.
    void fit() throws IOException {
        float[] lo={1e8f,1e8f,1e8f}, hi={-1e8f,-1e8f,-1e8f};
        for (int i=0;i<vertices.length;i+=6) for (int k=0;k<3;k++) {
            float v=vertices[i+k]; check(Math.abs(v)<1e8f);
            lo[k]=Math.min(lo[k],v); hi[k]=Math.max(hi[k],v);
        }
        // Some exporters place the arm span along Z. Rotate to face +Z.
        if (hi[2]-lo[2] > (hi[0]-lo[0])*1.4f) {
            for (int i=0;i<vertices.length;i+=6) {
                float x=vertices[i]; vertices[i]=vertices[i+2]; vertices[i+2]=-x;
            }
            float minX=lo[0],maxX=hi[0];
            lo[0]=lo[2]; hi[0]=hi[2]; lo[2]=-maxX; hi[2]=-minX;
        }
        float h=hi[1]-lo[1], reach=(hi[0]-lo[0])/(2*h), shoulder=0;
        if (h<1e-6f || reach<.25f || reach>.85f) throw new IOException("Use a Y-up humanoid T-pose");
        int samples=0;
        for (int i=0;i<vertices.length;i+=6) {
            for (int k=0;k<3;k++) vertices[i+k]=(vertices[i+k]-(hi[k]+lo[k])*.5f)/h;
            if (Math.abs(vertices[i])>reach*.6f) { shoulder+=vertices[i+1]; samples++; }
        }
        detectSkirt();
        faceForward();
        shoulder=Math.max(.22f,Math.min(.36f,shoulder/Math.max(1,samples)));
        joint(1,0,shoulder); joint(2,0,.43f);
        for (int side=0;side<2;side++) {
            int s=side==0?1:-1, a=3+side*3, leg=a+6;
            joint(a,s*.105f,shoulder); joint(a+1,s*(.105f+.43f*(reach-.105f)),shoulder);
            joint(a+2,s*(.105f+.79f*(reach-.105f)),shoulder);
            joint(leg,s*.055f,-.015f); joint(leg+1,s*.058f,-.245f); joint(leg+2,s*.06f,-.46f);
        }
        for (int i=0;i<vertices.length;i+=6) {
            if (vertices[i+5]>0) continue;
            float x=Math.abs(vertices[i]), y=vertices[i+1];
            int arm=vertices[i]>=0?3:6, leg=arm+6;
            if (y<.035f) {
                if (y>-.065f) blend(i,0,leg,(y+.065f)*10);
                else blend(i,leg,leg+1,(y+.29f)/.09f);
            } else if (y>shoulder+.06f && (x<.105f || longSkirt || y>shoulder+.11f)) {
                // Keep wide headwear off the shoulder and elbow joints.
                blend(i,2,1,(y-shoulder-.06f)/.035f);
            } else if (x>.075f && Math.abs(y-shoulder)<.11f) {
                if (x<.15f) blend(i,arm,1,(x-.075f)/.075f);
                else if (x>Math.abs(joints[(arm+2)*3])-.025f)
                    blend(i,arm+1,arm+2,(Math.abs(joints[(arm+2)*3])+.025f-x)/.05f);
                else blend(i,arm,arm+1,(Math.abs(joints[(arm+1)*3])+.04f-x)/.08f);
            } else blend(i,0,1,1-y/shoulder);
        }
        fitLowerBody();
    }

    // Smooth geometric and inferred weights only, preserving authored weights.
    // Weld UV splits for the solve, never the actual render vertices. Nearby
    // but disconnected surfaces (e.g. two trouser legs) stay independent.
    void smoothSkin() {
        int n=vertices.length/6;
        if (authored.cardinality()==n) return;
        int[] root=new int[n], head=new int[n], next=new int[indices.length];
        int[] table=new int[Integer.highestOneBit(n*2)<<1];
        java.util.Arrays.fill(head,-1);
        for (int i=0;i<n;i++) {
            int p=i*6;
            int hash=0;
            for (int k=0;k<3;k++) hash=31*hash+Math.round(vertices[p+k]*100000);
            int slot=(hash^(hash>>>16))&(table.length-1);
            root[i]=i;
            for (int probe=0;probe<32;probe++,slot=(slot+1)&(table.length-1)) {
                if (table[slot]==0) { table[slot]=i+1; break; }
                int other=table[slot]-1;
                int k=0;
                while (k<3 && vertices[p+k]==vertices[other*6+k]) k++;
                if (k==3) { root[i]=other; break; }
            }
        }
        for (int i=0;i<indices.length;i++) {
            int v=root[indices[i]];
            next[i]=head[v]; head[v]=i;
        }
        // A skirt or coat spanning both legs must not follow the two knees
        // in opposite directions. Fade out from actual crossing edges along
        // the surface, not through nearby layers of clothing or into boots.
        float[] bridge=new float[n];
        for (int e=0;e<indices.length;e++) {
            int a=root[indices[e]], b=root[indices[e%3==2?e-2:e+1]];
            if (vertices[a*6+1]>.015f || vertices[b*6+1]>.015f ||
                    (vertices[a*6]<0)==(vertices[b*6]<0)) continue;
            bridge[a]=bridge[b]=1;
        }
        for (int pass=0;pass<6;pass++) for (int e=0;e<indices.length;e++) {
            int t=(pass&1)==0?e:indices.length-1-e;
            int a=root[indices[t]], b=root[indices[t%3==2?t-2:t+1]];
            if (bridge[a]==bridge[b]) continue;
            if (bridge[a]<bridge[b]) { int temp=a; a=b; b=temp; }
            float dx=vertices[a*6]-vertices[b*6], dy=vertices[a*6+1]-vertices[b*6+1], dz=vertices[a*6+2]-vertices[b*6+2];
            bridge[b]=Math.max(bridge[b],bridge[a]-10*(float)Math.sqrt(dx*dx+dy*dy+dz*dz));
        }
        for (int i=0;i<n;i++) {
            int p=i*6;
            if (bridge[root[i]]<=0 || authored.get(i) || vertices[p+1]>.035f) continue;
            int leg=vertices[p]>=0?9:12;
            float follow=Math.min(1,(.035f-vertices[p+1])*10)*(1-bridge[root[i]]);
            if (longSkirt) follow=Math.min(follow,.42f*Math.min(1,Math.abs(vertices[p])/.07f));
            blend(p,0,leg,1-follow);
        }
        float[] result=new float[3*n], votes=new float[15];
        for (int pass=0;pass<3;pass++) {
            for (int i=0;i<n;i++) {
                if (root[i]!=i) continue;
                java.util.Arrays.fill(votes,0);
                int p=i*6;
                float count=0;
                for (int e=head[i];e>=0;e=next[e]) {
                    int start=e-e%3;
                    for (int t=start;t<start+3;t++) if (t!=e) {
                        int q=indices[t]*6;
                        float dx=vertices[q]-vertices[p], dy=vertices[q+1]-vertices[p+1], dz=vertices[q+2]-vertices[p+2];
                        float scale=1/(1+1600*(dx*dx+dy*dy+dz*dz));
                        votes[(int)vertices[q+3]]+=scale*vertices[q+5];
                        votes[(int)vertices[q+4]]+=scale*(1-vertices[q+5]);
                        count+=scale;
                    }
                }
                float self=Math.max(1,count);
                votes[(int)vertices[p+3]]+=self*vertices[p+5];
                votes[(int)vertices[p+4]]+=self*(1-vertices[p+5]);
                // Route opposing thighs through the pelvis on a continuous
                // hem or crotch. Otherwise a single edge spans two strides.
                float shared=Math.min(votes[9],votes[12]);
                votes[9]-=shared; votes[12]-=shared; votes[0]+=2*shared;
                int a=0;
                for (int k=1;k<15;k++) if (votes[k]>votes[a]) a=k;
                int b=a;
                for (int k=0;k<15;k++) if (k!=a && (PARENT[k]==a || PARENT[a]==k) &&
                        votes[k]>0 && (b==a || votes[k]>votes[b])) b=k;
                result[i*3]=a; result[i*3+1]=b;
                result[i*3+2]=a==b?1:votes[a]/(votes[a]+votes[b]);
            }
            for (int i=0;i<n;i++) if (!authored.get(i)) System.arraycopy(result,root[i]*3,vertices,i*6+3,3);
        }
    }

    private void detectSkirt() {
        int across=0, lower=0, wide=0;
        for (int i=0;i<vertices.length;i+=6) {
            float y=vertices[i+1];
            if (y<-.25f && y>-.42f) {
                lower++;
                if (Math.abs(vertices[i])<.018f) across++;
                if (Math.abs(vertices[i])>.12f) wide++;
            }
        }
        longSkirt=lower>40 && across*16>lower && wide*12>lower;
    }

    // A floor-length skirt hides the feet. Compare the upper torso silhouette
    // to the neck, requiring a clear overhang on just one side.
    private boolean torsoFacesBack() {
        float chestMin=1,chestMax=-1,neckMin=1,neckMax=-1;
        int chest=0,neck=0;
        for (int i=0;i<vertices.length;i+=6) {
            float y=vertices[i+1], z=vertices[i+2];
            if (Math.abs(vertices[i])>.015f || Math.abs(z)>.16f) continue;
            if (y>.22f && y<.29f) {
                chestMin=Math.min(chestMin,z); chestMax=Math.max(chestMax,z); chest++;
            } else if (y>.33f && y<.355f) {
                neckMin=Math.min(neckMin,z); neckMax=Math.max(neckMax,z); neck++;
            }
        }
        return chest>=20 && neck>=12 && neckMax-neckMin<.11f &&
                neckMin-chestMin>.04f && neckMin-chestMin-(chestMax-neckMax)>.035f;
    }

    // The gait solver bends knees toward +Z. Compare toe overhang on both
    // sides against the calves, ignoring trailing accessories and broad hems.
    private void faceForward() {
        if (!(longSkirt?torsoFacesBack():feetFaceBack())) return;
        // Rotate around Y before assigning left/right joints; preserve winding.
        for (int i=0;i<vertices.length;i+=6) {
            vertices[i]=-vertices[i]; vertices[i+2]=-vertices[i+2];
        }
    }

    private boolean feetFaceBack() {
        float[] lo={1,1,1,1}, hi={-1,-1,-1,-1};
        int[] count=new int[4];
        for (int i=0;i<vertices.length;i+=6) {
            float x=vertices[i], y=vertices[i+1], z=vertices[i+2];
            if (Math.abs(x)>.11f || Math.abs(z)>.112f) continue;
            int band=y<-.42f?0:Math.abs(y+.34f)<.04f?2:-1;
            if (band<0) continue;
            int k=band+(x<0?1:0);
            lo[k]=Math.min(lo[k],z); hi[k]=Math.max(hi[k],z); count[k]++;
        }
        for (int k=0;k<2;k++) {
            if (count[k]<8 || count[k+2]<8 || hi[k]-lo[k]>.18f) return false;
            float back=lo[k+2]-lo[k], front=hi[k]-hi[k+2];
            if (back-front<.02f) return false;
        }
        return true;
    }

    // A continuous hem crossing the midline should not split with the legs.
    // Also migrate old auto-weighted previews in memory without rewriting the cache.
    private void fitLowerBody() {
        for (int i=0;i<vertices.length;i+=6) {
            float y=vertices[i+1];
            if (y>-.065f) {
                if (longSkirt && y<.035f && vertices[i+3]==0 && vertices[i+4]>=9)
                    blend(i,0,(int)vertices[i+4],1-.42f*Math.min(1,Math.abs(vertices[i])/.07f)*(.035f-y)*10);
                continue;
            }
            int leg=vertices[i]>=0?9:12;
            if (vertices[i+3]!=leg || vertices[i+4]!=leg+1) continue;
            if (longSkirt) {
                float influence=Math.min(1,Math.abs(vertices[i])/.07f);
                blend(i,0,leg,1-.42f*influence);
            } else if (y<-.405f) {
                blend(i,leg+1,leg+2,(y+.46f)/.055f);
            }
        }
    }

    // Cluster by bind position and dominant joint. Smaller grids are used only
    // if the strips would exceed the original resource's byte budget.
    static int[] simplify(StudioRig r,int grid,boolean preserveUV) {
        int[] cells=new int[1<<16], keys=new int[cells.length], remap=new int[r.vertices.length/6];
        // A position cell may contain multiple UV islands (hair over skin,
        // opposite sides of a seam). Keep separate texture representatives.
        int[] next=!preserveUV || r.uv==null?null:new int[remap.length];
        int used=0;
        int[] slots=null;
        if (next!=null && r.images.size()>1) {
            slots=new int[remap.length];
            for (int[] batch:r.batches) for (int k=batch[0];k<batch[0]+batch[1];k++)
                slots[r.indices[k]]=batch[2];
        }
        for (int i=0;i<remap.length;i++) {
            int p=i*6;
            int key=jointForVertex(r,p);
            // Spend more of the Heather budget on faces and fingers. Keep the
            // scale tied to the joint already encoded in the cell key.
            boolean detail=preserveUV && (key==2 || key==5 || key==8);
            int resolution=detail?grid*5/4:grid;
            for (int k=0;k<3;k++) key=key*512+Math.round(r.vertices[p+k]*resolution);
            int slot=(key*0x9e3779b9)>>>16;
            while (cells[slot]!=0 && keys[slot]!=key) slot=(slot+1)&65535;
            int match=cells[slot]-1;
            if (next!=null) {
                while (match>=0 && ((slots!=null && slots[i]!=slots[match]) ||
                        Math.abs(r.uv[i*2]-r.uv[match*2])>.04f ||
                        Math.abs(r.uv[i*2+1]-r.uv[match*2+1])>.04f)) match=next[match];
            }
            if (match<0) {
                if (++used>11000) return null;
                if (next!=null) next[i]=cells[slot]-1;
                match=i;
                keys[slot]=key; cells[slot]=i+1;
            }
            remap[i]=match;
        }
        return remap;
    }

    static int jointForVertex(StudioRig r,int p) {
        return (int)r.vertices[p+(r.vertices[p+5]>=.5f?3:4)];
    }

    static int bone(String name) {
        String n=name.toLowerCase(Locale.ROOT).replaceAll("[^a-z0-9]","").replace("mixamorig","");
        // VRoid J_Bip_L_*, Blender .L/.R, Mixamo and VRM humanoid names.
        if (n.startsWith("jbipl")) n="left"+n.substring(5);
        if (n.startsWith("jbipr")) n="right"+n.substring(5);
        if (n.endsWith("hips") || n.equals("pelvis")) return 0;
        if (n.contains("spine") || n.contains("chest") || n.contains("shoulder")) return 1;
        if (n.endsWith("head") || n.endsWith("neck")) return 2;
        int a=n.contains("left") || n.endsWith("l")?3:n.contains("right") || n.endsWith("r")?6:-1;
        if (a<0) return -1;
        if (n.contains("hand") || n.contains("thumb") || n.contains("index") || n.contains("little") || n.contains("ringproximal") || n.contains("ringintermediate") || n.contains("ringdistal") || n.contains("middle")) return a+2;
        if (n.contains("forearm") || n.contains("lowerarm")) return a+1;
        if (n.contains("arm")) return a;
        if (n.contains("foot") || n.contains("toe")) return a+8;
        if (n.contains("upleg") || n.contains("upperleg") || n.contains("thigh")) return a+6;
        return n.contains("leg") || n.contains("shin") || n.contains("calf")?a+7:-1;
    }
}
