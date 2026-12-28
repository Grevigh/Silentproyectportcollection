package com.shcollection.port;

import android.app.Activity;
import android.content.Intent;
import android.net.Uri;
import android.opengl.GLSurfaceView;
import android.os.Bundle;
import android.view.*;
import android.widget.*;
import java.io.*;
import java.nio.channels.FileChannel;
import java.util.concurrent.*;

public final class ModStudioActivity extends Activity {
    private final StudioPreview preview=new StudioPreview();
    private final ExecutorService worker=Executors.newSingleThreadExecutor();
    private GLSurfaceView surface;
    private TextView status, picker;
    private File cache;
    private float lastX;
    private boolean active;
    private final Runnable tick=new Runnable() {
        public void run() {
            if (!active || preview.model==null || preview.pose==0) return;
            surface.requestRender(); surface.postDelayed(this,34);
        }
    };

    private int dp(int d) { return Math.round(getResources().getDisplayMetrics().density*d); }
    private TextView label(LinearLayout row,String text,View.OnClickListener action) {
        TextView v=new TextView(this);
        v.setText(text); v.setTextSize(13); v.setTextColor(0xfff1f5f9);
        v.setGravity(Gravity.CENTER); v.setPadding(dp(6),dp(10),dp(6),dp(10));
        if (action!=null) {
            v.setBackground(LiquidGlassTheme.makeGlassChip(dp(12),false));
            v.setOnClickListener(action); v.setMinHeight(dp(44));
        }
        LinearLayout.LayoutParams lp=row.getOrientation()==LinearLayout.HORIZONTAL?
                new LinearLayout.LayoutParams(0,-2,1):new LinearLayout.LayoutParams(-1,-2);
        lp.setMargins(dp(2),dp(3),dp(2),dp(3)); row.addView(v,lp);
        return v;
    }

    private void refresh() {
        surface.removeCallbacks(tick); surface.requestRender();
        if (active && preview.pose!=0) surface.postDelayed(tick,34);
    }

    @Override protected void onCreate(Bundle state) {
        super.onCreate(state);
        String game=getIntent().getStringExtra("game");
        if (!"sh2".equals(game) && !"sh3".equals(game) && !"sh4".equals(game)) { finish(); return; }
        cache=new File(getFilesDir(),game+"-studio.rig");
        LinearLayout root=new LinearLayout(this); root.setBackgroundColor(0xff0d111b);
        surface=new GLSurfaceView(this); surface.setEGLContextClientVersion(3);
        surface.setRenderer(preview); surface.setRenderMode(GLSurfaceView.RENDERMODE_WHEN_DIRTY);
        root.addView(surface,new LinearLayout.LayoutParams(0,-1,1));
        ScaleGestureDetector pinch=new ScaleGestureDetector(this,new ScaleGestureDetector.SimpleOnScaleGestureListener(){
            public boolean onScale(ScaleGestureDetector d) {
                preview.zoom=Math.max(.4f,Math.min(4,preview.zoom*d.getScaleFactor()));
                surface.requestRender(); return true;
            }
        });
        surface.setOnTouchListener((v,e)->{
            pinch.onTouchEvent(e);
            if (e.getPointerCount()==1 && e.getActionMasked()==MotionEvent.ACTION_MOVE) {
                preview.yaw+=(e.getX()-lastX)*280/Math.max(1,v.getWidth()); surface.requestRender();
            }
            lastX=e.getX(e.getActionMasked()==MotionEvent.ACTION_POINTER_UP && e.getActionIndex()==0?1:0);
            return true;
        });
        ScrollView scroll=new ScrollView(this);
        LinearLayout box=new LinearLayout(this); box.setOrientation(LinearLayout.VERTICAL);
        box.setPadding(dp(10),dp(8),dp(10),dp(8)); box.setBackground(LiquidGlassTheme.makeGlassPanel(dp(18),true));
        scroll.addView(box); root.addView(scroll,new LinearLayout.LayoutParams(dp(248),-1));
        label(box,"MOD STUDIO   /   "+game.toUpperCase(java.util.Locale.ROOT),null).setTextSize(17);
        status=label(box,"Preview only · Y-up T-pose\nSwipe to rotate · Pinch to zoom",null);
        picker=label(box,"Import GLB · Auto Rig",v->startActivityForResult(new Intent(Intent.ACTION_OPEN_DOCUMENT)
                .addCategory(Intent.CATEGORY_OPENABLE).setType("*/*"),1));
        String[] names={"T-Pose","Idle","Walk","Run"};
        TextView[] modes=new TextView[4];
        LinearLayout row=null;
        for (int i=0;i<4;i++) {
            if (i%2==0) { row=new LinearLayout(this); box.addView(row); }
            final int mode=i;
            modes[i]=label(row,names[i],v->{
                preview.pose=mode;
                for (TextView button:modes) button.setBackground(LiquidGlassTheme.makeGlassChip(dp(12),button==v));
                refresh();
            });
        }
        modes[0].performClick();
        label(box,"Skeleton · Off",v->{
            preview.skeleton=!preview.skeleton;
            ((TextView)v).setText(preview.skeleton?"Skeleton · On":"Skeleton · Off"); surface.requestRender();
        });
        label(box,"Back",v->finish()); setContentView(root);
        if (cache.isFile()) load(null);
    }

    private StudioRig readModel(Uri uri) throws Exception {
        if (uri==null) {
            try (DataInputStream in=new DataInputStream(new BufferedInputStream(new FileInputStream(cache)))) {
                return StudioRig.load(in);
            }
        }
        File temp=File.createTempFile("import-",".glb",getCacheDir());
        try {
            try (InputStream in=getContentResolver().openInputStream(uri); FileOutputStream out=new FileOutputStream(temp)) {
                byte[] buf=new byte[32768]; int total=0;
                for (int n;(n=in.read(buf))!=-1;) {
                    if ((total+=n)>48*1024*1024) throw new IOException("GLB limit: 48 MiB");
                    if (Thread.currentThread().isInterrupted()) throw new InterruptedIOException();
                    out.write(buf,0,n);
                }
            }
            try (FileInputStream file=new FileInputStream(temp)) {
                return new StudioGlb(file.getChannel().map(FileChannel.MapMode.READ_ONLY,0,temp.length())).build();
            }
        } finally { temp.delete(); }
    }

    private void load(Uri uri) {
        picker.setEnabled(false); status.setText(uri==null?"Loading preview…":"Fitting skeleton…");
        worker.execute(()->{
            try {
                StudioRig r=readModel(uri);
                if (uri!=null) {
                    File tmp=File.createTempFile("rig-",".tmp",getFilesDir());
                    try {
                        try (DataOutputStream out=new DataOutputStream(new BufferedOutputStream(new FileOutputStream(tmp)))) { r.save(out); }
                        if (Thread.currentThread().isInterrupted()) return;
                        if (!tmp.renameTo(cache)) throw new IOException("Cannot save preview");
                    } finally { tmp.delete(); }
                }
                runOnUiThread(()->{
                    if (isDestroyed() || isFinishing()) return;
                    preview.model=r; preview.zoom=1; preview.yaw=0; picker.setEnabled(true);
                    status.setText("Preview · "+r.indices.length/3+" triangles\n"+r.mapped+" mapped · "+(r.vertices.length/6-r.mapped)+" auto");
                    refresh();
                });
            } catch (Exception | StackOverflowError e) {
                runOnUiThread(()->{ picker.setEnabled(true); status.setText("Cannot load preview. Use an uncompressed GLB under 48 MiB."); });
            }
        });
    }

    @Override protected void onActivityResult(int code,int result,Intent data) {
        super.onActivityResult(code,result,data);
        if (code==1 && result==RESULT_OK && data!=null && data.getData()!=null) load(data.getData());
    }
    @Override protected void onResume() { super.onResume(); active=true; if (surface!=null) { surface.onResume(); refresh(); } }
    @Override protected void onPause() { active=false; if (surface!=null) { surface.removeCallbacks(tick); surface.onPause(); } super.onPause(); }
    @Override protected void onDestroy() { worker.shutdownNow(); super.onDestroy(); }
}
