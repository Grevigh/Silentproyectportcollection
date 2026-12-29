package com.shcollection.port;

import android.graphics.Canvas;
import android.graphics.Paint;
import android.opengl.GLSurfaceView;
import android.view.MotionEvent;
import android.view.View;
import android.widget.TextView;

// Side views use the same orthographic projection as StudioPreview.
final class StudioBrush extends View {
    static final String[] NAMES={"Pelvis","Chest","Head","L shoulder","L elbow","L wrist","R shoulder","R elbow","R wrist",
            "L hip","L knee","L ankle","R hip","R knee","R ankle"};
    static final String[] VIEWS={"Front","Side A","Back","Side B"};
    final StudioPreview preview;
    final GLSurfaceView surface;
    final Paint pen=new Paint(Paint.ANTI_ALIAS_FLAG);
    final float dp;
    StudioEdit edit;
    TextView selection, partnerLabel;
    boolean painting,through;
    int angle,bone=1,partner=-1;
    float radius=22, weight=1;
    private float touchX,touchY,dx,dy;
    private boolean dragging;

    StudioBrush(GLSurfaceView s,StudioPreview p) {
        super(s.getContext()); surface=s; preview=p;
        dp=getResources().getDisplayMetrics().density;
        setVisibility(GONE);
    }
    float scale() { return .81f*Math.min(getWidth(),getHeight())*preview.zoom; }
    int axis() { return angle%2==0?0:2; }
    float sign() { return angle<2?1:-1; }
    float x(int i) { return getWidth()*.5f+scale()*sign()*edit.rig.joints[i*3+axis()]; }
    float y(int i) { return getHeight()*.5f-scale()*edit.rig.joints[i*3+1]; }
    void update() {
        selection.setText(NAMES[bone]+"  ▾");
        if (partner==bone) partner=-1;
        partnerLabel.setText("Blend with: "+(partner<0?"Auto":NAMES[partner])+"  ▾");
        preview.selected=isShown()?bone:-1;
        surface.requestRender(); invalidate();
    }
    void change(Runnable action) {
        synchronized (edit.rig) { action.run(); preview.revision++; }
        update();
    }
    @Override protected void onDraw(Canvas c) {
        if (edit==null) return;
        pen.setStrokeWidth(1.5f*dp);
        if (!painting) {
            pen.setColor(0xbbffffff);
            for (int i=1;i<15;i++) {
                int parent=StudioRig.PARENT[i]; c.drawLine(x(i),y(i),x(parent),y(parent),pen);
            }
            for (int i=0;i<15;i++) {
                pen.setColor(0xdd141414); c.drawCircle(x(i),y(i),6*dp,pen);
                pen.setColor(0xffeeeeee); c.drawCircle(x(i),y(i),4*dp,pen);
            }
            pen.setColor(0xffffad54); c.drawCircle(x(bone),y(bone),7*dp,pen);
        } else if (dragging) {
            pen.setColor(0xffffffff); pen.setStyle(Paint.Style.STROKE);
            c.drawCircle(touchX,touchY,radius*dp,pen); pen.setStyle(Paint.Style.FILL);
        }
    }
    @Override public boolean onTouchEvent(MotionEvent e) {
        if (edit==null || !isEnabled()) return true;
        touchX=e.getX(); touchY=e.getY();
        switch (e.getActionMasked()) {
            case MotionEvent.ACTION_DOWN:
                if (!painting) {
                    float best=24*dp;
                    int pick=-1;
                    for (int i=0;i<15;i++) {
                        float distance=(float)Math.hypot(touchX-x(i),touchY-y(i));
                        if (distance<best || (distance==best && i==bone)) { best=distance; pick=i; }
                    }
                    if (pick<0) return true;
                    bone=pick; dx=x(bone)-touchX; dy=y(bone)-touchY;
                }
                edit.begin(); dragging=true; update(); break;
            case MotionEvent.ACTION_MOVE: break;
            case MotionEvent.ACTION_CANCEL:
                if (dragging) change(edit::undo);
                dragging=false; invalidate(); return true;
            case MotionEvent.ACTION_UP: dragging=false; invalidate(); return true;
            default: return true;
        }
        if (dragging) {
            float px=sign()*(touchX-getWidth()*.5f)/scale(), py=(getHeight()*.5f-touchY)/scale();
            if (painting) change(()->edit.paint(bone,partner,axis(),axis()==0?sign():-sign(),px,py,radius*dp/scale(),weight,through));
            else if (e.getActionMasked()==MotionEvent.ACTION_MOVE)
                change(()->edit.move(bone,axis(),px+sign()*dx/scale(),py-dy/scale()));
        }
        return true;
    }
}
