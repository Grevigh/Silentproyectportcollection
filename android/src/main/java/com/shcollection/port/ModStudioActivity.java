package com.shcollection.port;

import android.app.Activity;
import android.content.Intent;
import android.content.res.ColorStateList;
import android.graphics.drawable.GradientDrawable;
import android.graphics.drawable.RippleDrawable;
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
    private TextView status, picker, empty;
    private File cache, source, pcArchive;
    private TextView pcButton;
    private static final int PC_ARCHIVE=30, PNG_EXPORT=100, PNG_IMPORT=200;
    private boolean heather, james;
    private TextView apply, export, reset, textures;
    private StudioBrush brush;
    private LinearLayout advanced, editor, main, paintTools;
    private TextView rigButton, editButton, finishRig;
    private int savedPose;
    private boolean savedSkeleton;
    private File weightFile(long key) { return new File(getFilesDir(),"sh3-"+Long.toHexString(key)+".weights"); }
    private long fingerprint, pendingFingerprint;
    private boolean ready;
    private float lastX;
    private boolean active;
    private final Runnable tick=new Runnable() {
        public void run() {
            if (!active || preview.model==null || preview.pose==0) return;
            surface.requestRender(); surface.postDelayed(this,34);
        }
    };

    private int dp(int d) { return Math.round(getResources().getDisplayMetrics().density*d); }
    private static final int TEXT=0xffeeeeee, MUTED=0xffb0b0b0, PANEL=0xff171717;

    private void style(TextView v,boolean selected) {
        GradientDrawable bg=new GradientDrawable();
        bg.setColor(selected?TEXT:0xff292929);
        bg.setCornerRadius(dp(5));
        v.setBackground(new RippleDrawable(ColorStateList.valueOf(selected?0x22000000:0x22ffffff),bg,null));
        v.setTextColor(selected?PANEL:TEXT);
    }

    private LinearLayout row(LinearLayout box) {
        LinearLayout r=new LinearLayout(this); box.addView(r); return r;
    }

    private void choices(LinearLayout box,boolean material,String... names) {
        TextView title=label(box,material?"Material":"Motion",null);
        title.setTextSize(12); title.setGravity(Gravity.START);
        title.setTextColor(MUTED);
        LinearLayout strip=row(box);
        TextView[] buttons=new TextView[names.length];
        for (int i=0;i<names.length;i++) {
            final int index=i;
            TextView button=buttons[i]=label(strip,names[i],v->{
                for (int k=0;k<buttons.length;k++) {
                    buttons[k].setSelected(k==index);
                    style(buttons[k],k==index);
                }
                if (material) { preview.material=index; surface.requestRender(); }
                else { preview.pose=index; refresh(); }
            });
            button.setPadding(dp(1),0,dp(1),0); button.setTextSize(12);
            button.setSelected(i==0);
            if (i==0) style(button,true);
        }
    }

    private TextView label(LinearLayout row,String text,View.OnClickListener action) {
        TextView v=new TextView(this);
        v.setText(text); v.setTextSize(13); v.setTextColor(TEXT);
        v.setGravity(Gravity.CENTER); v.setPadding(dp(5),dp(4),dp(5),dp(4));
        if (action!=null) {
            style(v,false);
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
        pcArchive=new File(getFilesDir(),"sh3-player.arc");
        james="sh2".equals(game);
        cache=new File(getFilesDir(),james?"sh2-james.mod":heather?"sh3-heather.mod":game+"-studio.rig");
        source=new File(getFilesDir(),game+"-studio.glb");
        String target="sh2".equals(game)?"James":"sh3".equals(game)?"Heather":"Henry";
        LinearLayout root=new LinearLayout(this); root.setBackgroundColor(PANEL);
        surface=new GLSurfaceView(this); surface.setEGLContextClientVersion(3);
        surface.setRenderer(preview); surface.setRenderMode(GLSurfaceView.RENDERMODE_WHEN_DIRTY);
        FrameLayout stage=new FrameLayout(this);
        stage.addView(surface); brush=new StudioBrush(surface,preview); stage.addView(brush);
        empty=new TextView(this);
        empty.setText("No model loaded"); empty.setTextColor(MUTED);
        stage.addView(empty,new FrameLayout.LayoutParams(-2,-2,Gravity.CENTER));
        root.addView(stage,new LinearLayout.LayoutParams(0,-1,1));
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
        box.setPadding(dp(14),dp(12),dp(14),dp(12));
        scroll.setBackgroundColor(PANEL);
        int width=Math.min(dp(316),Math.max(dp(240),getResources().getDisplayMetrics().widthPixels*39/100));
        LinearLayout.LayoutParams panel=new LinearLayout.LayoutParams(width,-1);
        scroll.addView(box); root.addView(scroll,panel);
        TextView heading=label(box,target+"  /  "+game.toUpperCase(java.util.Locale.ROOT),null);
        heading.setGravity(Gravity.START); heading.setTextSize(20); heading.setTypeface(android.graphics.Typeface.DEFAULT_BOLD);
        status=label(box,"GLB, VRM or ZIP · 48 MiB max",null);
        status.setGravity(Gravity.START); status.setTextSize(12); status.setTextColor(MUTED);
        main=column(box);
        picker=label(main,"Import",v->startActivityForResult(new Intent(Intent.ACTION_OPEN_DOCUMENT)
                .addCategory(Intent.CATEGORY_OPENABLE).setType("*/*"),1));
        apply=label(main,(heather || james)?"Apply":"Enable in-game mesh test",v->saveRig());
        reset=label(main,(heather || james)?"Restore original":"Disable mesh test",v->{
            if (heather && pcArchive.exists()) {
                boolean removed=pcArchive.delete();
                if (removed && source.isFile()) { load(null); return; }
                status.setText(removed?"PC mod removed · previous mods resume on restart":"Cannot remove PC mod");
            }
            else status.setText(!cache.exists() || cache.delete()?"Original mesh · next launch":"Cannot restore mesh");
            controls(true);
        });
        editButton=label(box,"Edit",v->{
            boolean show=advanced.getVisibility()!=View.VISIBLE;
            advanced.setVisibility(show?View.VISIBLE:View.GONE);
            main.setVisibility(show?View.GONE:View.VISIBLE);
            editButton.setText(show?"Back":"Edit"); scroll.scrollTo(0,0);
        });
        advanced=column(box); advanced.setVisibility(View.GONE);
        if (heather || james) label(advanced,"AI mod guide",v->aiGuide());
        if (heather) rigButton=label(advanced,"Joints & weights",v->openRig());
        if (heather) textures=label(advanced,"PNG textures",v->textureMenu());
        else textures=label(advanced,"PNG clothing",v->clothingMenu());
        if (heather) pcButton=label(advanced,"Import PC mod · chrpl.arc",v->
                new android.app.AlertDialog.Builder(this).setTitle("PC player archive")
                        .setMessage("Choose an extracted chrpl.arc with the original PC layout. Uses 158 MiB. Overrides GLB and PNG mods until removed.")
                        .setNegativeButton("Cancel",null).setPositiveButton("Choose file",(d,i)->startActivityForResult(
                                new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("*/*"),PC_ARCHIVE)).show());
        choices(advanced,true,"Studio","Clay","Metal","Unlit");
        choices(advanced,false,"T-Pose","Idle","Walk","Run");
        LinearLayout tools=row(advanced);
        label(tools,"Skeleton · Off",v->{
            preview.skeleton=!preview.skeleton;
            v.setSelected(preview.skeleton);
            style((TextView)v,preview.skeleton);
            ((TextView)v).setText(preview.skeleton?"Skeleton · On":"Skeleton · Off"); surface.requestRender();
        });
        label(tools,"Reset view",v->{ preview.zoom=1; preview.yaw=0; surface.requestRender(); });
        export=label(advanced,"Export original GLB",v->startActivityForResult(new Intent(Intent.ACTION_CREATE_DOCUMENT)
                .addCategory(Intent.CATEGORY_OPENABLE).setType("model/gltf-binary")
                .putExtra(Intent.EXTRA_TITLE,game+"-mod.glb"),2));
        editor=column(box); editor.setVisibility(View.GONE);
        if (heather) buildRigControls();
        controls(true); setContentView(root);
        if (heather && pcArchive.isFile()) status.setText("PC mod active · chrpl.arc");
        else if (source.isFile() || (!heather && !james && cache.isFile())) load(null);
    }

    private LinearLayout column(LinearLayout parent) {
        LinearLayout box=new LinearLayout(this); box.setOrientation(LinearLayout.VERTICAL);
        parent.addView(box); return box;
    }

    private void aiGuide() {
        if (!heather) { aiPrompt(-1); return; }
        new android.app.AlertDialog.Builder(this).setTitle("AI mod guide")
                .setItems(new String[]{"New 3D model","Edit a PNG texture"},(dialog,i)->{
                    if (i==0) { aiPrompt(-1); return; }
                    String[] maps=new String[StudioHeather.WIDTH.length];
                    for (int j=0;j<maps.length;j++) maps[j]="Map "+(j+1)+" · "+StudioHeather.WIDTH[j]+" × "+StudioHeather.HEIGHT[j];
                    new android.app.AlertDialog.Builder(this).setTitle("Original Heather")
                            .setItems(maps,(menu,slot)->aiPrompt(slot)).show();
                }).show();
    }

    private void aiPrompt(int slot) {
        boolean model=slot<0;
        String map=model?"":"Map "+(slot+1);
        EditText idea=new EditText(this);
        idea.setHint(model?"Describe your character":"Describe the new look");
        idea.setMaxLines(3);
        String steps=model?
                "1. Copy the prompt into a 3D tool like Meshy or Tripo.\n2. Download a textured GLB.\n3. Import it here, check Walk and Run in Edit, then Apply and restart.":
                "1. In PNG textures, export "+map+".\n2. Send the PNG and prompt to an image editor.\n3. Import the result into "+map+" and restart SH3. Restore original first if a custom model is active.";
        new android.app.AlertDialog.Builder(this).setTitle(model?"New 3D model":map)
                .setMessage(steps).setView(idea).setNegativeButton("Cancel",null)
                .setPositiveButton("Copy prompt",(dialog,which)->{
                    String description=idea.getText().toString().trim();
                    if (description.isEmpty()) description=model?"[YOUR CHARACTER]":"[YOUR EDIT]";
                    String prompt=model?
                            "Create a game-ready 3D model of "+description+". One full-body humanoid, upright Y-up T-pose, arms horizontal, palms down, feet apart. Keep gaps between limbs and torso. Use fitted clothes and short hair, no props, floor or base. Aim for 15,000 triangles with clean loops at knees, hips and elbows. Export uncompressed GLB 2.0 with UVs and one embedded base-color PNG.":
                            "Edit this flat game UV texture: "+description+". Return a "+StudioHeather.WIDTH[slot]+" x "+StudioHeather.HEIGHT[slot]+" PNG. Preserve alpha, seams, silhouettes and exact pixel positions. Change paint only inside the existing pieces. No crop, rotation, lighting, text or 3D render.";
                    android.content.ClipboardManager clipboard=getSystemService(android.content.ClipboardManager.class);
                    clipboard.setPrimaryClip(android.content.ClipData.newPlainText("Mod prompt",prompt));
                    if (android.os.Build.VERSION.SDK_INT<33) Toast.makeText(this,"Prompt copied",Toast.LENGTH_SHORT).show();
                }).show();
    }

    private void openRig() {
        advanced.setVisibility(View.GONE); editButton.setVisibility(View.GONE);
        editor.setVisibility(View.VISIBLE); brush.setVisibility(View.VISIBLE);
        savedPose=preview.pose; savedSkeleton=preview.skeleton;
        preview.pose=0; preview.zoom=1; preview.yaw=brush.angle*90;
        preview.skeleton=false;
        status.setText("Move joints or paint weights · orange = selected influence");
        brush.update(); refresh();
    }

    private void slider(String name,int min,int max,int initial,java.util.function.IntConsumer update) {
        TextView caption=label(paintTools,name+initial,null);
        SeekBar bar=new SeekBar(this); bar.setMax(max-min); bar.setProgress(initial-min);
        bar.setProgressTintList(ColorStateList.valueOf(TEXT));
        bar.setThumbTintList(ColorStateList.valueOf(TEXT));
        bar.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener(){
            public void onStartTrackingTouch(SeekBar b) {}
            public void onStopTrackingTouch(SeekBar b) {}
            public void onProgressChanged(SeekBar b,int value,boolean user) {
                caption.setText(name+(min+value)); update.accept(min+value);
            }
        });
        paintTools.addView(bar,new LinearLayout.LayoutParams(-1,dp(36)));
    }

    private void buildRigControls() {
        finishRig=label(editor,"Save rig & preview",v->saveEdit()); style(finishRig,true);
        LinearLayout joint=row(editor);
        brush.selection=label(joint,"Chest",v->new android.app.AlertDialog.Builder(this).setTitle("Select joint")
                .setItems(StudioBrush.NAMES,(dialog,i)->{ brush.bone=i; brush.update(); }).show());
        label(joint,"Front  ↻",v->{
            brush.angle=(brush.angle+1)%4; preview.yaw=brush.angle*90;
            ((TextView)v).setText(StudioBrush.VIEWS[brush.angle]+"  ↻"); brush.update();
        });
        LinearLayout modes=row(editor);
        TextView move=label(modes,"Move joints",null), paint=label(modes,"Paint weights",null);
        View.OnClickListener choose=v->{
            brush.painting=v==paint; style(move,v==move); style(paint,v==paint);
            paintTools.setVisibility(brush.painting?View.VISIBLE:View.GONE); brush.invalidate();
        };
        move.setMinHeight(dp(44)); paint.setMinHeight(dp(44));
        move.setOnClickListener(choose); paint.setOnClickListener(choose);
        paintTools=column(editor); choose.onClick(move);
        String[] partners=new String[StudioBrush.NAMES.length+1];
        partners[0]="Auto · keep existing influence";
        System.arraycopy(StudioBrush.NAMES,0,partners,1,StudioBrush.NAMES.length);
        brush.partnerLabel=label(paintTools,"Blend with: Auto",v->new android.app.AlertDialog.Builder(this)
                .setTitle("Second joint").setItems(partners,(dialog,i)->{ brush.partner=i-1; brush.update(); }).show());
        slider("Weight % · ",0,100,100,n->brush.weight=n/100f);
        slider("Brush size · ",3,56,22,n->brush.radius=n);
        label(paintTools,"Surface only",v->{ brush.through=!brush.through;
            ((TextView)v).setText(brush.through?"Through all layers":"Surface only"); });
        LinearLayout actions=row(editor);
        label(actions,"Undo",v->brush.change(brush.edit::undo));
        label(actions,"Reset auto-rig",v->brush.change(brush.edit::reset));
    }

    private void saveEdit() {
        if (!ready) return;
        controls(false); status.setText("Saving rig…");
        StudioEdit edit=brush.edit;
        worker.execute(()->{
            try {
                edit.save(weightFile(fingerprint),fingerprint);
                runOnUiThread(()->{
                    if (isDestroyed() || isFinishing()) return;
                    brush.setVisibility(View.GONE); preview.selected=-1; preview.yaw=0;
                    preview.pose=savedPose; preview.skeleton=savedSkeleton;
                    editor.setVisibility(View.GONE); advanced.setVisibility(View.VISIBLE); editButton.setVisibility(View.VISIBLE);
                    done("Rig saved. Go back and tap Apply."); refresh();
                });
            } catch (IOException e) { done("Cannot save rig · retry"); }
        });
    }

    @Override public void onBackPressed() {
        if (editor!=null && editor.getVisibility()==View.VISIBLE) saveEdit();
        else if (advanced!=null && advanced.getVisibility()==View.VISIBLE) editButton.performClick();
        else super.onBackPressed();
    }

    private void controls(boolean ready) {
        this.ready=ready;
        boolean pc=heather && pcArchive.isFile();
        if (rigButton!=null) {
            rigButton.setEnabled(ready && brush.edit!=null); rigButton.setAlpha(rigButton.isEnabled()?1:.45f);
            finishRig.setEnabled(ready); brush.setEnabled(ready);
            enableChildren(editor,ready);
        }
        picker.setEnabled(ready && !pc);
        empty.setText(pc?"PC mod · in-game preview":"No model loaded");
        empty.setVisibility(ready && preview.model==null?View.VISIBLE:View.GONE);
        style(picker,!pc && preview.model==null);
        style(apply,!pc && preview.model!=null);
        textures.setEnabled(ready && !pc); textures.setAlpha(textures.isEnabled()?1f:.45f);
        if (heather) {
            pcButton.setEnabled(ready);
            reset.setText(pc?"Remove PC mod":"Restore original");
        }
        apply.setEnabled(ready && !pc && preview.model!=null);
        reset.setEnabled(ready && (pc || cache.exists()));
        export.setEnabled(ready && source.isFile());
        for (TextView v:new TextView[]{picker,apply,reset,export}) v.setAlpha(v.isEnabled()?1f:.45f);
    }

    private void enableChildren(ViewGroup parent,boolean enabled) {
        for (int i=0;i<parent.getChildCount();i++) {
            View v=parent.getChildAt(i); v.setEnabled(enabled);
            if (v instanceof ViewGroup) enableChildren((ViewGroup)v,enabled);
        }
    }

    private StudioRig parse(File glb) throws Exception {
        try (FileInputStream file=new FileInputStream(glb)) {
            java.nio.ByteBuffer bytes=file.getChannel().map(FileChannel.MapMode.READ_ONLY,0,glb.length());
            if (heather) {
                java.util.zip.CRC32 crc=new java.util.zip.CRC32(); crc.update(bytes.duplicate());
                pendingFingerprint=(glb.length()<<32) | crc.getValue();
            }
            return new StudioGlb(bytes).build();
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

    private File textureFile(int slot) {
        if (!heather) return new File(getFilesDir(),james?"sh2-jacket.bgra":"sh4-shirt-"+slot+".p8");
        return new File(getFilesDir(),"sh3-heather-"+slot+".bgra");
    }

    private void clothingMenu() {
        String[] names=james?new String[]{"Jacket & hands · 512 × 512"}:
                new String[]{"Shirt · 256 × 256","Sleeves · 256 × 128"};
        new android.app.AlertDialog.Builder(this).setTitle("Original clothing").setItems(names,(d,slot)->{
            File file=textureFile(slot);
            String[] actions=file.isFile()?new String[]{"Import PNG","Restore original"}:new String[]{"Import PNG"};
            new android.app.AlertDialog.Builder(this).setTitle(names[slot]).setItems(actions,(menu,i)->{
                if (i==1) status.setText(file.delete()?"Restored · restart game":"Cannot restore clothing");
                else startActivityForResult(new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE)
                        .setType("image/png"),PNG_IMPORT+slot);
            }).show();
        }).show();
    }

    private void textureMenu() {
        String[] names=new String[4+StudioHeather.OUTFITS.length];
        for (int i=0;i<names.length;i++) names[i]=(i<4?"Map "+(i+1)+" · ":"")+StudioHeather.label(i)+
                (textureFile(i).isFile()?" · Custom":"");
        new android.app.AlertDialog.Builder(this).setTitle("Heather · PC textures")
                .setItems(names,(dialog,slot)->{
                    File file=textureFile(slot);
                    String[] actions=file.isFile()?new String[]{"Export original PNG","Import PNG","Restore this map"}:
                            new String[]{"Export original PNG","Import PNG"};
                    new android.app.AlertDialog.Builder(this).setTitle(names[slot]).setItems(actions,(menu,action)->{
                        if (action==2) { status.setText(file.delete()?"Map restored · restart SH3":"Cannot restore map"); return; }
                        Intent intent=new Intent(action==0?Intent.ACTION_CREATE_DOCUMENT:Intent.ACTION_OPEN_DOCUMENT)
                                .addCategory(Intent.CATEGORY_OPENABLE).setType("image/png");
                        if (action==0) intent.putExtra(Intent.EXTRA_TITLE,"Heather-"+StudioHeather.entry(slot)+"-Map-"+(StudioHeather.map(slot)+1)+".png");
                        startActivityForResult(intent,(action==0?PNG_EXPORT:PNG_IMPORT)+slot);
                    }).show();
                }).show();
    }

    private void textureDocument(int slot,boolean importing,Uri uri) {
        controls(false); status.setText(importing?"Reading PNG…":"Exporting original map…");
        worker.execute(()->{
            int map=StudioHeather.map(slot);
            int w=heather?StudioHeather.WIDTH[map]:james?512:256;
            int h=heather?StudioHeather.HEIGHT[map]:james?512:slot==0?256:128;
            android.graphics.Bitmap bitmap=null;
            try {
                byte[] bytes;
                if (heather) {
                    File exe=ProjectStorage.findSh3PcExe(this);
                    if (exe==null) throw new IOException();
                    bytes=StudioHeather.original(new File(exe.getParentFile(),"data/chrpl.arc"),slot);
                } else bytes=new byte[w*h*4];
                java.nio.IntBuffer pixels=java.nio.ByteBuffer.wrap(bytes).order(java.nio.ByteOrder.LITTLE_ENDIAN).asIntBuffer();
                int[] colors=new int[w*h];
                if (importing) {
                    android.graphics.BitmapFactory.Options options=new android.graphics.BitmapFactory.Options();
                    options.inJustDecodeBounds=true;
                    try (InputStream in=getContentResolver().openInputStream(uri)) {
                        android.graphics.BitmapFactory.decodeStream(in,null,options);
                    }
                    if (options.outWidth!=w || options.outHeight!=h || !"image/png".equals(options.outMimeType)) {
                        done("Expected a "+w+" × "+h+" PNG"); return;
                    }
                    try (InputStream in=getContentResolver().openInputStream(uri)) {
                        bitmap=android.graphics.BitmapFactory.decodeStream(in);
                    }
                    if (bitmap==null || bitmap.getWidth()!=w || bitmap.getHeight()!=h) throw new IOException();
                    bitmap.getPixels(colors,0,w,0,0,w,h);
                    pixels.put(colors);
                    File tmp=File.createTempFile("map-",".tmp",getFilesDir());
                    try {
                        try (FileOutputStream out=new FileOutputStream(tmp)) {
                            if (heather || james) out.write(bytes);
                            else StudioClothing.writeShirt(colors,h,out);
                        }
                        if (!tmp.renameTo(textureFile(slot))) throw new IOException();
                    } finally { tmp.delete(); }
                    done(heather && slot>=4?"Restart SH3 and equip the matching costume":cache.exists()?"Map saved · Restore original to use it instead of a model":"Map installed · restart game");
                } else {
                    pixels.get(colors);
                    bitmap=android.graphics.Bitmap.createBitmap(colors,w,h,android.graphics.Bitmap.Config.ARGB_8888);
                    try (OutputStream out=getContentResolver().openOutputStream(uri,"wt")) {
                        if (out==null || !bitmap.compress(android.graphics.Bitmap.CompressFormat.PNG,100,out)) throw new IOException();
                    }
                    done("Original map exported · "+w+" × "+h);
                }
            } catch (IOException | RuntimeException e) { done(heather?"Check the SH3 archive and PNG file":"Check the PNG file"); }
            finally { if (bitmap!=null) bitmap.recycle(); }
        });
    }

    private void writePlayer(StudioRig rig,OutputStream out) throws IOException {
        int[] pixels=new int[512*512];
        float[] uv=new float[rig.vertices.length/3];
        android.graphics.Bitmap atlas=android.graphics.Bitmap.createBitmap(512,512,android.graphics.Bitmap.Config.ARGB_8888);
        try {
            android.graphics.Canvas canvas=new android.graphics.Canvas(atlas);
            canvas.drawColor(0xffbec7d0);
            android.graphics.Paint filter=new android.graphics.Paint(android.graphics.Paint.FILTER_BITMAP_FLAG);
            int cols=rig.images.size()<2?1:rig.images.size()<=4?2:3, tile=512/cols;
            for (int i=0;i<rig.images.size();i++) {
                byte[] data=rig.images.get(i);
                android.graphics.BitmapFactory.Options opt=new android.graphics.BitmapFactory.Options();
                opt.inJustDecodeBounds=true;
                android.graphics.BitmapFactory.decodeByteArray(data,0,data.length,opt);
                int size=Math.max(opt.outWidth,opt.outHeight);
                if (size<=0 || size>8192) continue;
                opt.inJustDecodeBounds=false; opt.inSampleSize=1;
                while (size>=2*tile*opt.inSampleSize) opt.inSampleSize*=2;
                android.graphics.Bitmap map=android.graphics.BitmapFactory.decodeByteArray(data,0,data.length,opt);
                if (map==null) continue;
                int x=i%cols*tile,y=i/cols*tile;
                try { canvas.drawBitmap(map,null,new android.graphics.Rect(x,y,x+tile,y+tile),filter); }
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
                StudioEdit edit=heather?new StudioEdit(r):null;
                boolean restored=edit!=null && edit.load(weightFile(pendingFingerprint),pendingFingerprint);
                runOnUiThread(()->{
                    if (isDestroyed() || isFinishing()) return;
                    brush.edit=edit; fingerprint=pendingFingerprint;
                    preview.model=r; preview.zoom=1; preview.yaw=0;
                    String skin=restored?"Edited rig":r.authored.cardinality()>0?"Source rig":r.mapped>0?"Mapped rig":"Auto-rig";
                    done(r.indices.length/3+" tris · "+r.images.size()+" maps · "+skin+
                            (uri!=null && cache.exists()?"\nApply to replace previous mod":""));
                    refresh();
                });
            } catch (Exception | StackOverflowError e) { done("Use one GLB or compatible VRM, directly or in a ZIP · 48 MiB unpacked max"); }
        });
    }

    @Override protected void onActivityResult(int code,int result,Intent data) {
        super.onActivityResult(code,result,data);
        if (result!=RESULT_OK || data==null || data.getData()==null) return;
        Uri uri=data.getData();
        if (heather && code==PC_ARCHIVE) {
            controls(false); status.setText("Checking PC archive…");
            worker.execute(()->{
                try (InputStream in=getContentResolver().openInputStream(uri)) {
                    File exe=ProjectStorage.findSh3PcExe(this);
                    if (in==null || exe==null) throw new IOException();
                    StudioHeather.installArchive(new File(exe.getParentFile(),"data/chrpl.arc"),in,pcArchive);
                    runOnUiThread(()->{ preview.model=null; brush.edit=null; refresh(); });
                    done("PC mod installed · restart SH3");
                } catch (IOException | RuntimeException e) { done("Check chrpl.arc layout and free storage"); }
            });
        }
        else if (code>=PNG_IMPORT && code<PNG_IMPORT+(heather?4+StudioHeather.OUTFITS.length:james?1:2))
            textureDocument(code-PNG_IMPORT,true,uri);
        else if (heather && code>=PNG_EXPORT && code<PNG_EXPORT+4+StudioHeather.OUTFITS.length)
            textureDocument(code-PNG_EXPORT,false,uri);
        else if (code==1) load(uri);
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
