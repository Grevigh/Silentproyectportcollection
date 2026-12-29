package com.shcollection.port;

import android.opengl.GLSurfaceView;
import android.opengl.Matrix;
import android.os.SystemClock;
import java.nio.*;
import javax.microedition.khronos.egl.EGLConfig;
import javax.microedition.khronos.opengles.GL10;
import static android.opengl.GLES30.*;

final class StudioPreview implements GLSurfaceView.Renderer {
    volatile StudioRig model;
    volatile float yaw, zoom=1;
    volatile int pose, material;
    private int stage, stageSize, finish, tint, surfaceProps, projection;
    volatile boolean skeleton;
    volatile int selected=-1, revision;
    private int uploadedRevision, highlight;
    private ByteBuffer editBuffer;
    private StudioRig uploaded;
    private final int[] buffers=new int[4];
    private final int[] textures=new int[8];
    private int textured;
    private final float[] bones=new float[15*16], view=new float[16];
    private float aspect;
    private int program, camera, palette, lines;
    private final long start=SystemClock.uptimeMillis();

    private static int shader(int type,String source) {
        int id=glCreateShader(type);
        glShaderSource(id,source);
        glCompileShader(id);
        return id;
    }

    private static int link(String vertex,String fragment) {
        int vs=shader(GL_VERTEX_SHADER,vertex), fs=shader(GL_FRAGMENT_SHADER,fragment);
        int id=glCreateProgram(); glAttachShader(id,vs); glAttachShader(id,fs);
        glLinkProgram(id); glDeleteShader(vs); glDeleteShader(fs);
        int[] ok=new int[1]; glGetProgramiv(id,GL_LINK_STATUS,ok,0);
        if (ok[0]!=0) return id;
        android.util.Log.e("StudioPreview",glGetProgramInfoLog(id)); glDeleteProgram(id); return 0;
    }

    @Override public void onSurfaceCreated(GL10 gl,EGLConfig config) {
        uploaded=null;
        glClearColor(.046f,.056f,.083f,1);
        // One full-screen triangle: softbox glow, elliptical plinth and contact shadow.
        String backgroundVS="#version 300 es\n"+
                "out vec2 q; void main(){ q=vec2((gl_VertexID<<1)&2,gl_VertexID&2)*2.-1.;gl_Position=vec4(q,0.,1.);}";
        String backgroundFS="#version 300 es\nprecision highp float; in vec2 q; uniform vec2 size; out vec4 color;"+
                "void main(){ vec2 p=vec2(q.x*size.x,q.y); vec2 l=p-vec2(-.62,.55),r=p-vec2(.78,.18);"+
                "vec3 c=vec3(.029,.043,.093)+vec3(.04,.31,.37)/(1.+3.*dot(l,l))+vec3(.36,.10,.34)/(1.+3.*dot(r,r));"+
                "c+=vec3(.15,.16,.26)*max(0.,1.-.86*dot(p,p));"+
                "vec2 floorP=(p+vec2(0.,size.y))*vec2(1.,5.5);float d=length(floorP);"+
                "float edge=max(fwidth(d),.001);float ring=1.-smoothstep(.0,edge*1.6,abs(d-.62));"+
                "vec3 glow=mix(vec3(.32,.91,1.),vec3(.99,.53,.84),smoothstep(-.6,.6,p.x));"+
                "c+=glow*(.08*(1.-smoothstep(.6,.63,d))+.55*ring+.08/(1.+40.*abs(d-.62)));"+
                "c*=.99-.64*(1.-smoothstep(.0,.31,d));color=vec4(c,1.);}";
        stage=link(backgroundVS,backgroundFS);
        if (stage!=0) stageSize=glGetUniformLocation(stage,"size");
        String modelVS="#version 300 es\n"+
                "layout(location=0) in vec3 pos; layout(location=1) in vec3 skin; layout(location=2) in vec2 tex;"+
                "out float influence; uniform int selected; out vec2 uv; uniform mat4 view,bones[15]; uniform vec3 projection; out vec3 p; void main(){"+
                "influence=selected<0?-1.:(int(skin.x)==selected?skin.z:0.)+(int(skin.y)==selected?1.-skin.z:0.);vec4 v=vec4(pos,1.); p=(view*mix(bones[int(skin.y)]*v,bones[int(skin.x)]*v,skin.z)).xyz;"+
                "gl_Position=vec4(p*projection,1.);uv=tex;gl_PointSize=7.;}";
        String modelFS="#version 300 es\nprecision highp float;"+
                "in float influence; in vec2 uv; uniform sampler2D albedo; uniform bool textured; in vec3 p; uniform bool overlay;"+
                "uniform int finish; uniform vec4 tint; uniform vec2 props; out vec4 color; void main(){"+
                "if(overlay){color=vec4(1.,.66,.25,1.);return;}"+
                "vec3 n=normalize(cross(dFdx(p),dFdy(p))); if(n.z<0.) n=-n;"+
                "vec4 base=tint; if(textured) base*=texture(albedo,uv); if(base.a<.4) discard;"+
                "if(influence>=0.){color=vec4(mix(base.rgb*.35,vec3(1.,.35,.12),influence),1.);return;}"+
                "if(finish==3){color=vec4(base.rgb,1.);return;}"+
                "float metal=props.x,rough=props.y;"+
                "if(finish==1){base.rgb=vec3(.95,.58,.42);metal=0.;rough=.88;}"+
                "if(finish==2){base.rgb=vec3(.63,.78,.91);metal=1.;rough=.18;}"+
                "float key=max(0.,dot(n,normalize(vec3(-.5,.72,.8))));float rim=1.-clamp(n.z,0.,1.);"+
                "vec3 edge=mix(vec3(.12,.84,1.),vec3(1.,.28,.65),n.x*.5+.5);"+
                "float gloss=pow(max(0.,dot(n,normalize(vec3(-.32,.46,1.)))),mix(84.,7.,rough));"+
                "vec3 lit=base.rgb*(vec3(.48,.51,.59)+vec3(.67,.62,.56)*key);"+
                "vec3 env=mix(vec3(.07,.10,.23),vec3(.75,.91,1.),smoothstep(-.12,.29,n.y));"+
                "env+=vec3(.83,.61,.45)*(1.-smoothstep(.01,.17,abs(n.y+.28)));"+
                "lit=mix(lit,env*base.rgb,metal*(1.-rough*.65));"+
                "lit+=edge*rim*rim*.52+gloss*(.08+.58*metal)*(1.-rough*.75);color=vec4(lit,1.);}";
        program=link(modelVS,modelFS);
        if (program==0) return;
        highlight=glGetUniformLocation(program,"selected");
        finish=glGetUniformLocation(program,"finish");
        projection=glGetUniformLocation(program,"projection");
        tint=glGetUniformLocation(program,"tint");
        surfaceProps=glGetUniformLocation(program,"props");
        glUseProgram(program);
        palette=glGetUniformLocation(program,"bones[0]");
        camera=glGetUniformLocation(program,"view");
        lines=glGetUniformLocation(program,"overlay");
        glGenBuffers(4,buffers,0);
        textured=glGetUniformLocation(program,"textured");
        java.util.Arrays.fill(textures,0);
        glEnableVertexAttribArray(0); glEnableVertexAttribArray(1);
    }

    @Override public void onSurfaceChanged(GL10 gl,int width,int height) {
        aspect=(float)width/Math.max(1,height); glViewport(0,0,width,height);
    }

    private void upload(StudioRig r) {
        // Reuse the staging allocation for both buffers. No per-frame mesh uploads.
        ByteBuffer tmp=ByteBuffer.allocateDirect(Math.max(168,Math.max(r.vertices.length,r.indices.length))*4)
                .order(ByteOrder.nativeOrder());
        uploadRig(r,tmp);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER,buffers[1]);
        tmp.asIntBuffer().put(r.indices);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER,r.indices.length*4,tmp,GL_STATIC_DRAW);
        glDeleteTextures(textures.length,textures,0);
        java.util.Arrays.fill(textures,0);
        if (r.uv!=null) {
            glBindBuffer(GL_ARRAY_BUFFER,buffers[3]);
            tmp.asFloatBuffer().put(r.uv);
            glBufferData(GL_ARRAY_BUFFER,r.uv.length*4,tmp,GL_STATIC_DRAW);
            glVertexAttribPointer(2,2,GL_FLOAT,false,8,0);
            for (int i=0;i<r.images.size();i++) uploadTexture(i,r.images.get(i));
        }
        uploaded=r;
    }

    private void uploadRig(StudioRig r,ByteBuffer tmp) {
        glBindBuffer(GL_ARRAY_BUFFER,buffers[0]);
        tmp.asFloatBuffer().put(r.vertices);
        glBufferData(GL_ARRAY_BUFFER,r.vertices.length*4,tmp,GL_STATIC_DRAW);
        FloatBuffer f=tmp.asFloatBuffer();
        for (int i=1;i<15;i++) {
            int parent=StudioRig.PARENT[i];
            f.put(r.joints,parent*3,3).put(parent).put(parent).put(1);
            f.put(r.joints,i*3,3).put(i).put(i).put(1);
        }
        glBindBuffer(GL_ARRAY_BUFFER,buffers[2]);
        glBufferData(GL_ARRAY_BUFFER,168*4,tmp,GL_STATIC_DRAW);
    }

    private void uploadTexture(int slot,byte[] data) {
        android.graphics.BitmapFactory.Options opt=new android.graphics.BitmapFactory.Options();
        opt.inJustDecodeBounds=true;
        android.graphics.BitmapFactory.decodeByteArray(data,0,data.length,opt);
        int size=Math.max(opt.outWidth,opt.outHeight);
        if (size<=0 || size>8192) return;
        opt.inJustDecodeBounds=false; opt.inSampleSize=1;
        while (size>512*opt.inSampleSize) opt.inSampleSize*=2;
        android.graphics.Bitmap bitmap=android.graphics.BitmapFactory.decodeByteArray(data,0,data.length,opt);
        if (bitmap==null) return;
        try {
            glGenTextures(1,textures,slot); glBindTexture(GL_TEXTURE_2D,textures[slot]);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
            android.opengl.GLUtils.texImage2D(GL_TEXTURE_2D,0,bitmap,0);
        } finally { bitmap.recycle(); }
    }

    private final float[] gait=new float[6];

    private void animate(StudioRig r,int mode) {
        float time=(SystemClock.uptimeMillis()-start)*.001f;
        float phase=time*(mode==3?1.55f:mode==2?.95f:.32f);
        phase-=(float)Math.floor(phase);
        float wave=(float)Math.cos(phase*2*Math.PI);
        float stride=mode==3?34:mode==2?21:0;
        Matrix.setIdentityM(bones,0);
        if (mode>=2) {
            float bob=StudioGait.solve(r,phase,mode==3,gait);
            Matrix.translateM(bones,0,.008f*(float)Math.sin(phase*2*Math.PI),bob,0);
        } else if (mode==1) Matrix.translateM(bones,0,0,wave*.004f,0);
        for (int i=1;i<15;i++) {
            int o=i*16;
            System.arraycopy(bones,StudioRig.PARENT[i]*16,bones,o,16);
            if (mode==0) continue;
            float x=r.joints[i*3],y=r.joints[i*3+1],z=r.joints[i*3+2],side=x>=0?1:-1;
            Matrix.translateM(bones,o,x,y,z);
            if (i==3 || i==6) {
                Matrix.rotateM(bones,o,side*wave*stride,1,0,0);
                Matrix.rotateM(bones,o,-side*(77+wave*2),0,0,1);
            } else if (i>=9 && mode>=2) Matrix.rotateM(bones,o,gait[i-9],1,0,0);
            else if (i==1) Matrix.rotateM(bones,o,wave*4,0,1,0);
            Matrix.translateM(bones,o,-x,-y,-z);
        }
    }

    private void bind(int id) {
        glBindBuffer(GL_ARRAY_BUFFER,id);
        glVertexAttribPointer(0,3,GL_FLOAT,false,24,0);
        glVertexAttribPointer(1,3,GL_FLOAT,false,24,12);
    }

    @Override public void onDrawFrame(GL10 gl) {
        glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT);
        float z=1.62f*zoom*Math.min(1,aspect);
        if (stage!=0) {
            glDisable(GL_DEPTH_TEST); glUseProgram(stage);
            glUniform2f(stageSize,aspect,z*.5f); glDrawArrays(GL_TRIANGLES,0,3);
        }
        StudioRig r=model;
        if (r==null || program==0) return;
        glUseProgram(program);
        synchronized (r) {
            if (uploaded!=r) {
                editBuffer=null;
                upload(r);
            } else if (uploadedRevision!=revision) {
                int bytes=Math.max(168,r.vertices.length)*4;
                if (editBuffer==null) editBuffer=ByteBuffer.allocateDirect(bytes).order(ByteOrder.nativeOrder());
                uploadRig(r,editBuffer);
            }
            uploadedRevision=revision;
            animate(r,pose);
        }
        glUniform1i(highlight,selected);
        glUniform3f(projection,z/aspect,z,-.85f);
        glUniform1i(finish,material);
        glUniform4f(tint,.78f,.84f,.94f,1);
        glUniform2f(surfaceProps,0,.65f);
        Matrix.setIdentityM(view,0);
        Matrix.rotateM(view,0,yaw,0,1,0);
        glUniformMatrix4fv(camera,1,false,view,0);
        glUniformMatrix4fv(palette,15,false,bones,0);
        glEnable(GL_DEPTH_TEST); glUniform1i(lines,0); bind(buffers[0]);
        if (r.uv!=null) glEnableVertexAttribArray(2);
        if (r.batches.isEmpty()) {
            glUniform1i(textured,0);
            glDrawElements(GL_TRIANGLES,r.indices.length,GL_UNSIGNED_INT,0);
        }
        for (int i=0;i<r.batches.size();i++) {
            int[] batch=r.batches.get(i);
            float[] mat=r.materials.get(i);
            glUniform4fv(tint,1,mat,0);
            glUniform2fv(surfaceProps,1,mat,4);
            int id=batch[2]<0?0:textures[batch[2]];
            glUniform1i(textured,id==0?0:1);
            glBindTexture(GL_TEXTURE_2D,id);
            glDrawElements(GL_TRIANGLES,batch[1],GL_UNSIGNED_INT,batch[0]*4);
        }
        glDisableVertexAttribArray(2); glUniform1i(textured,0);
        if (skeleton) {
            glDisable(GL_DEPTH_TEST); glUniform1i(lines,1); bind(buffers[2]);
            glDrawArrays(GL_LINES,0,28); glDrawArrays(GL_POINTS,0,28);
        }
    }
}
