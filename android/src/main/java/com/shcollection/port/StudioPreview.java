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
    volatile int pose;
    volatile boolean skeleton;
    private StudioRig uploaded;
    private final int[] buffers=new int[3];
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

    @Override public void onSurfaceCreated(GL10 gl,EGLConfig config) {
        uploaded=null;
        glClearColor(.046f,.056f,.083f,1);
        int vs=shader(GL_VERTEX_SHADER,"#version 300 es\n"+
                "layout(location=0) in vec3 pos; layout(location=1) in vec3 skin;"+
                "uniform mat4 view, bones[15]; out vec3 p; void main(){"+
                "vec4 v=vec4(pos,1.0); vec4 a=bones[int(skin.x)]*v; vec4 b=bones[int(skin.y)]*v;"+
                "gl_Position=view*mix(b,a,skin.z); p=gl_Position.xyz; gl_PointSize=7.0;}");
        int fs=shader(GL_FRAGMENT_SHADER,"#version 300 es\nprecision highp float;"+
                "in vec3 p; uniform bool overlay; out vec4 color; void main(){"+
                "vec3 n=normalize(cross(dFdx(p),dFdy(p)));"+
                "float d=0.28+0.72*abs(dot(n,normalize(vec3(0.3,0.6,1.0))));"+
                "color=overlay?vec4(1.0,0.45,0.15,1.0):vec4(vec3(0.74,0.85,0.97)*d,1.0);}");
        program=glCreateProgram(); glAttachShader(program,vs); glAttachShader(program,fs);
        glLinkProgram(program); glDeleteShader(vs); glDeleteShader(fs);
        int[] ok=new int[1]; glGetProgramiv(program,GL_LINK_STATUS,ok,0);
        if (ok[0]==0) {
            android.util.Log.e("StudioPreview",glGetProgramInfoLog(program)); program=0; return;
        }
        glUseProgram(program);
        palette=glGetUniformLocation(program,"bones[0]");
        camera=glGetUniformLocation(program,"view");
        lines=glGetUniformLocation(program,"overlay");
        glGenBuffers(3,buffers,0);
        glEnableVertexAttribArray(0); glEnableVertexAttribArray(1);
    }

    @Override public void onSurfaceChanged(GL10 gl,int width,int height) {
        aspect=(float)width/Math.max(1,height); glViewport(0,0,width,height);
    }

    private void upload(StudioRig r) {
        // Reuse the staging allocation for both buffers. No per-frame mesh uploads.
        ByteBuffer tmp=ByteBuffer.allocateDirect(Math.max(168,Math.max(r.vertices.length,r.indices.length))*4)
                .order(ByteOrder.nativeOrder());
        glBindBuffer(GL_ARRAY_BUFFER,buffers[0]);
        tmp.asFloatBuffer().put(r.vertices);
        glBufferData(GL_ARRAY_BUFFER,r.vertices.length*4,tmp,GL_STATIC_DRAW);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER,buffers[1]);
        tmp.asIntBuffer().put(r.indices);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER,r.indices.length*4,tmp,GL_STATIC_DRAW);
        FloatBuffer f=tmp.asFloatBuffer();
        for (int i=1;i<15;i++) {
            int parent=StudioRig.PARENT[i];
            f.put(r.joints,parent*3,3).put(parent).put(parent).put(1);
            f.put(r.joints,i*3,3).put(i).put(i).put(1);
        }
        glBindBuffer(GL_ARRAY_BUFFER,buffers[2]);
        glBufferData(GL_ARRAY_BUFFER,168*4,tmp,GL_STATIC_DRAW);
        uploaded=r;
    }

    private void animate(StudioRig r,int mode) {
        float time=(SystemClock.uptimeMillis()-start)*.001f;
        float wave=(float)Math.sin(time*(mode==3?10:mode==2?6:2));
        float stride=mode==3?44:mode==2?27:0;
        Matrix.setIdentityM(bones,0);
        if (mode!=0) Matrix.translateM(bones,0,0,mode==1?wave*.005f:Math.abs(wave)*.022f,0);
        for (int i=1;i<15;i++) {
            int o=i*16;
            System.arraycopy(bones,StudioRig.PARENT[i]*16,bones,o,16);
            if (mode==0) continue;
            float x=r.joints[i*3],y=r.joints[i*3+1],side=x>=0?1:-1;
            Matrix.translateM(bones,o,x,y,0);
            if (i==3 || i==6) {
                Matrix.rotateM(bones,o,-side*wave*stride,1,0,0);
                Matrix.rotateM(bones,o,-side*(77+wave*2),0,0,1);
            } else if (i==9 || i==12) Matrix.rotateM(bones,o,side*wave*stride,1,0,0);
            else if (i==10 || i==13) Matrix.rotateM(bones,o,Math.max(0,-side*wave)*stride,1,0,0);
            else if (i==1) Matrix.rotateM(bones,o,wave*4,0,1,0);
            Matrix.translateM(bones,o,-x,-y,0);
        }
    }

    private void bind(int id) {
        glBindBuffer(GL_ARRAY_BUFFER,id);
        glVertexAttribPointer(0,3,GL_FLOAT,false,24,0);
        glVertexAttribPointer(1,3,GL_FLOAT,false,24,12);
    }

    @Override public void onDrawFrame(GL10 gl) {
        glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT);
        StudioRig r=model;
        if (r==null || program==0) return;
        if (uploaded!=r) upload(r);
        animate(r,pose);
        float z=1.7f*zoom*Math.min(1,aspect);
        Matrix.setIdentityM(view,0); Matrix.scaleM(view,0,z/aspect,z,-.85f);
        Matrix.rotateM(view,0,yaw,0,1,0);
        glUniformMatrix4fv(camera,1,false,view,0);
        glUniformMatrix4fv(palette,15,false,bones,0);
        glEnable(GL_DEPTH_TEST); glUniform1i(lines,0); bind(buffers[0]);
        glDrawElements(GL_TRIANGLES,r.indices.length,GL_UNSIGNED_INT,0);
        if (skeleton) {
            glDisable(GL_DEPTH_TEST); glUniform1i(lines,1); bind(buffers[2]);
            glDrawArrays(GL_LINES,0,28); glDrawArrays(GL_POINTS,0,28);
        }
    }
}
