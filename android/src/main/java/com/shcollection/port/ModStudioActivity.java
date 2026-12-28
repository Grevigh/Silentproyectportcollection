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
    private File cache, source;
    private boolean heather, james;
    private TextView apply, export, reset;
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
        heather="sh3".equals(game);
        james="sh2".equals(game);
        cache=new File(getFilesDir(),james?"sh2-james.mod":heather?"sh3-heather.mod":game+"-studio.rig");
        source=new File(getFilesDir(),game+"-studio.glb");
        String target="sh2".equals(game)?"James":"sh3".equals(game)?"Heather":"Henry";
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
        label(box,"MODS · "+game.toUpperCase(java.util.Locale.ROOT)+" / "+target,null).setTextSize(17);
        status=label(box,"Preview only · Y-up T-pose\nSwipe to rotate · Pinch to zoom",null);
        picker=label(box,"Import GLB / ZIP",v->startActivityForResult(new Intent(Intent.ACTION_OPEN_DOCUMENT)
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
        apply=label(box,(heather || james)?"Apply "+target+" · Experimental":"Enable in-game mesh test",v->saveRig());
        reset=label(box,(heather || james)?"Restore Original":"Disable mesh test",v->{
            status.setText(!cache.exists() || cache.delete()?"Original model · next launch":"Cannot disable test");
            controls(true);
        });
        export=label(box,"Export original GLB",v->startActivityForResult(new Intent(Intent.ACTION_CREATE_DOCUMENT)
                .addCategory(Intent.CATEGORY_OPENABLE).setType("model/gltf-binary")
                .putExtra(Intent.EXTRA_TITLE,game+"-mod.glb"),2));
        controls(true);
        label(box,"Back",v->finish()); setContentView(root);
        if (source.isFile() || (!heather && !james && cache.isFile())) load(null);
    }

    private void controls(boolean ready) {
        picker.setEnabled(ready);
        apply.setEnabled(ready && preview.model!=null);
        reset.setEnabled(ready && cache.exists());
        export.setEnabled(ready && source.isFile());
        for (TextView v:new TextView[]{picker,apply,reset,export}) v.setAlpha(v.isEnabled()?1f:.45f);
    }

    private StudioRig parse(File glb) throws Exception {
        try (FileInputStream file=new FileInputStream(glb)) {
            return new StudioGlb(file.getChannel().map(FileChannel.MapMode.READ_ONLY,0,glb.length())).build();
        }
    }

    private StudioRig readModel(Uri uri) throws Exception {
        if (uri==null) {
            if (source.isFile()) return parse(source);
            try (DataInputStream in=new DataInputStream(new BufferedInputStream(new FileInputStream(cache)))) {
                return StudioRig.load(in);
            }
        }
        File temp=File.createTempFile("import-",".glb",getFilesDir());
        try {
            try (InputStream in=getContentResolver().openInputStream(uri); FileOutputStream out=new FileOutputStream(temp)) {
                if (in==null) throw new IOException();
                StudioPackage.unpack(in,out);
            }
            StudioRig rig=parse(temp);
            if (Thread.currentThread().isInterrupted() || !temp.renameTo(source)) throw new IOException();
            return rig;
        } finally { temp.delete(); }
    }

    private void done(String message) {
        runOnUiThread(()->{
            if (isDestroyed() || isFinishing()) return;
            controls(true); status.setText(message);
        });
    }

    private void writePlayer(StudioRig rig,OutputStream out) throws IOException {
        int[] pixels=new int[512*512];
        float[] uv=new float[rig.vertices.length/3];
        android.graphics.Bitmap atlas=android.graphics.Bitmap.createBitmap(512,512,android.graphics.Bitmap.Config.ARGB_8888);
        try {
            android.graphics.Canvas canvas=new android.graphics.Canvas(atlas);
            canvas.drawColor(0xffbec7d0);
            int cols=rig.images.size()<2?1:rig.images.size()<=4?2:3, tile=512/cols;
            for (int i=0;i<rig.images.size();i++) {
                byte[] data=rig.images.get(i);
                android.graphics.BitmapFactory.Options opt=new android.graphics.BitmapFactory.Options();
                opt.inJustDecodeBounds=true;
                android.graphics.BitmapFactory.decodeByteArray(data,0,data.length,opt);
                int size=Math.max(opt.outWidth,opt.outHeight);
                if (size<=0 || size>8192) continue;
                opt.inJustDecodeBounds=false; opt.inSampleSize=1;
                while (size>tile*opt.inSampleSize) opt.inSampleSize*=2;
                android.graphics.Bitmap map=android.graphics.BitmapFactory.decodeByteArray(data,0,data.length,opt);
                if (map==null) continue;
                int x=i%cols*tile,y=i/cols*tile;
                try { canvas.drawBitmap(map,null,new android.graphics.Rect(x,y,x+tile,y+tile),null); }
                finally { map.recycle(); }
            }
            atlas.getPixels(pixels,0,512,0,0,512,512);
            for (int[] batch:rig.batches) {
                int slot=batch[2]; if (slot<0) continue;
                for (int i=batch[0];i<batch[0]+batch[1];i++) {
                    int v=rig.indices[i]*2;
                    for (int k=0;k<2;k++) {
                        float f=rig.uv[v+k];
                        if (f<0 || f>1) f-=(float)Math.floor(f);
                        uv[v+k]=((k==0?slot%cols:slot/cols)*tile+.5f+f*(tile-1))/512f;
                    }
                }
            }
        } finally { atlas.recycle(); }
        if (james) {
            StudioJames.write(rig,uv,pixels,out);
        } else {
            File exe=ProjectStorage.findSh3PcExe(this);
            if (exe==null) throw new IOException("Missing SH3");
            StudioHeather.write(new File(exe.getParentFile(),"data/chrpl.arc"),rig,uv,pixels,out);
        }
    }

    private void saveRig() {
        StudioRig rig=preview.model;
        if (rig==null) return;
        controls(false);
        worker.execute(()->{
            try {
                File tmp=File.createTempFile("rig-",".tmp",getFilesDir());
                try {
                    try (DataOutputStream out=new DataOutputStream(new BufferedOutputStream(new FileOutputStream(tmp)))) { if (heather || james) writePlayer(rig,out); else rig.save(out); }
                    if (Thread.currentThread().isInterrupted() || !tmp.renameTo(cache)) throw new IOException();
                } finally { tmp.delete(); }
                done(james?"James mod ready · restart SH2":heather?"Heather mod ready · restart SH3":"Next launch: System → Mod Studio\nManual mesh test · no textures");
            } catch (IOException | RuntimeException e) { done(james?"Cannot apply · try a simpler T-pose model":heather?"Cannot apply · check SH3 archive and model":"Cannot enable mesh test"); }
        });
    }

    private void load(Uri uri) {
        controls(false); status.setText(uri==null?"Loading preview…":"Fitting skeleton…");
        worker.execute(()->{
            try {
                StudioRig r=readModel(uri);
                runOnUiThread(()->{
                    if (isDestroyed() || isFinishing()) return;
                    preview.model=r; preview.zoom=1; preview.yaw=0;
                    done(r.indices.length/3+" tris · "+r.images.size()+" maps\n"+(r.mapped-r.inferred)+" named · "+r.inferred+" inferred · "+(r.vertices.length/6-r.mapped)+" auto"+
                            (uri!=null && cache.exists()?"\nApply to replace previous mod":""));
                    refresh();
                });
            } catch (Exception | StackOverflowError e) { done("Use one GLB or a ZIP with one GLB · 48 MiB unpacked max"); }
        });
    }

    @Override protected void onActivityResult(int code,int result,Intent data) {
        super.onActivityResult(code,result,data);
        if (result!=RESULT_OK || data==null || data.getData()==null) return;
        Uri uri=data.getData();
        if (code==1) load(uri);
        else if (code==2) {
            controls(false);
            worker.execute(()->{
                try {
                    try (InputStream in=new FileInputStream(source); OutputStream out=getContentResolver().openOutputStream(uri,"wt")) {
                        if (out==null) throw new IOException();
                        StudioPackage.copy(in,out,48*1024*1024);
                    }
                    done("Original GLB exported");
                } catch (Exception e) { done("Cannot export GLB"); }
            });
        }
    }
    @Override protected void onResume() { super.onResume(); active=true; if (surface!=null) { surface.onResume(); refresh(); } }
    @Override protected void onPause() { active=false; if (surface!=null) { surface.removeCallbacks(tick); surface.onPause(); } super.onPause(); }
    @Override protected void onDestroy() { worker.shutdownNow(); super.onDestroy(); }
}
