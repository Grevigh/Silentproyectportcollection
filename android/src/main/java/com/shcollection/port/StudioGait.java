package com.shcollection.port;

// Sagittal two-link IK in normalized model units. No per-frame allocations.
final class StudioGait {
    static float solve(StudioRig rig,float phase,boolean run,float[] angles) {
        float amplitude=rig.longSkirt ? .055f : run ? .132f : .096f;
        float stance=run ? .38f : .56f;
        float bob=(float)Math.cos(4*Math.PI*(phase-stance*.5f));
        float pelvis=rig.longSkirt ? -.01f : run ? -.037f-.013f*bob : -.014f+.004f*bob;
        for (int side=0;side<2;side++) {
            float p=phase+side*.5f;
            if (p>=1) p-=1;
            float swing=Math.max(0,(p-stance)/(1-stance));
            float lift=(float)Math.sin(Math.PI*swing);
            lift*=lift;
            // Uniform backwards travel while planted, then return over the ground.
            float forward=p<stance ? amplitude*(1-2*p/stance)
                    : -amplitude*(float)Math.cos(Math.PI*swing);
            int j=(9+side*3)*3+1;
            float thigh=rig.joints[j]-rig.joints[j+3];
            float shin=rig.joints[j+3]-rig.joints[j+6];
            if (!(thigh>.01f && shin>.01f)) {
                angles[side*3]=angles[side*3+1]=angles[side*3+2]=0;
                continue;
            }
            float down=thigh+shin+pelvis-lift*(rig.longSkirt?.025f:run?.115f:.052f);
            double cosine=(down*down+forward*forward-thigh*thigh-shin*shin)/(2*thigh*shin);
            double knee=Math.acos(Math.max(-1,Math.min(1,cosine)));
            double hip=-Math.atan2(forward,down)-Math.atan2(shin*Math.sin(knee),thigh+shin*Math.cos(knee));
            int o=side*3;
            angles[o]=(float)Math.toDegrees(hip);
            angles[o+1]=(float)Math.toDegrees(knee);
            // Cancel both parent rotations on contact; toe down only during swing.
            angles[o+2]=-angles[o]-angles[o+1]+lift*(1-swing)*(run?34:15);
        }
        return pelvis;
    }
}
