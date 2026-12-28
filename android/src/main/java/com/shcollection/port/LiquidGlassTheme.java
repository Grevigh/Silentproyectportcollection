package com.shcollection.port;

import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.RectF;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;

/**
 * Minimalist PS4 Translucent Wireframe + Liquid Glass visual theme engine.
 * Designed for zero per-frame object allocations during touch overlay drawing so low-end
 * devices incur zero GC pressure while the Vulkan game runs underneath.
 */
public final class LiquidGlassTheme {
    private static final Paint fill = new Paint(Paint.ANTI_ALIAS_FLAG);
    private static final Paint stroke = new Paint(Paint.ANTI_ALIAS_FLAG);
    private static final Paint text = new Paint(Paint.ANTI_ALIAS_FLAG);
    private static final Paint badgeFill = new Paint(Paint.ANTI_ALIAS_FLAG);
    private static final Paint badgeText = new Paint(Paint.ANTI_ALIAS_FLAG);
    private static final RectF tmp = new RectF();
    private static final Path path = new Path();

    static {
        stroke.setStyle(Paint.Style.STROKE);
        stroke.setStrokeCap(Paint.Cap.ROUND);
        stroke.setStrokeJoin(Paint.Join.ROUND);
        text.setTextAlign(Paint.Align.CENTER);
        badgeText.setTextAlign(Paint.Align.CENTER);
        badgeText.setTypeface(Typeface.DEFAULT_BOLD);
    }

    private LiquidGlassTheme() {}

    public static int withAlpha(int rgb, int alpha) {
        int a = Math.max(0, Math.min(255, alpha));
        return (rgb & 0x00FFFFFF) | (a << 24);
    }

    // Action icons (AAA mobile horror vector icon set — zero allocations per frame)
    public static final int ICON_NONE = 0;
    public static final int ICON_SHIELD = 1;
    public static final int ICON_PUNCH = 2;
    public static final int ICON_KICK = 3;
    public static final int ICON_BEAST = 4;
    // Silent Hill per-game action icons
    public static final int ICON_HAND = 5;       // Action / Interact (SH2/SH3/SH4)
    public static final int ICON_FLASHLIGHT = 6; // Flashlight toggle (SH2/SH3)
    public static final int ICON_SPRINT = 7;     // Run / Dash (SH2/SH3/SH4)
    public static final int ICON_MAP = 8;        // Map (SH2/SH3)
    public static final int ICON_CROSSHAIR = 9;  // Ready / Aim / Charge weapon (R2)
    public static final int ICON_EYE = 10;       // Search / Look camera (L2)
    public static final int ICON_BAG = 11;       // Equip / Inventory (SH4 Y)
    public static final int ICON_CANCEL = 12;    // Cancel / Back / Dodge (SH4 B)
    public static final int ICON_STEP_L = 13;    // Strafe Left (L1)
    public static final int ICON_STEP_R = 14;    // Strafe Right (R1)
    // Action-RPG icons (Chaos Legion)
    public static final int ICON_SWORD = 15;     // Sword Slash / Attack
    public static final int ICON_LEGION = 16;    // Summon / Legion Crest
    public static final int ICON_JUMP = 17;      // Aerial Jump / Dodge

    // PS4 geometric face symbols (drawn with crisp vector primitives, zero font variance)
    public static final int PS_NONE = 0;
    public static final int PS_TRIANGLE = 1; // Top (Y)
    public static final int PS_SQUARE = 2;   // Left (X)
    public static final int PS_CIRCLE = 3;   // Right (B)
    public static final int PS_CROSS = 4;    // Bottom (A)

    /**
     * Deterministic zero-allocation Silent Hill organic rim grunge:
     * Subtle dark olive moss patina + dried crimson blood smears & splatter flecks
     * clinging organically along the outer rim of each mobile button.
     */
    public static void drawSilentHillRimGrunge(Canvas c, float cx, float cy, float r,
                                               int seed, boolean pressed, float opacity) {
        // 1. Subtle moss/grime patina cluster hugging one rim arc
        double mossBase = ((seed * 137) % 360) * Math.PI / 180.0;
        for (int i = 0; i < 6; i++) {
            double ang = mossBase + (i - 2.5) * 0.24;
            float dist = r * (0.93f + ((seed + i * 19) % 10) * 0.012f);
            float mx = cx + (float) Math.cos(ang) * dist;
            float my = cy + (float) Math.sin(ang) * dist;
            float mr = r * (0.045f + ((seed + i * 7) % 5) * 0.015f);
            int mossRgb = (i % 2 == 0) ? 0x2F4A37 : 0x46634D;
            fill.setColor(withAlpha(mossRgb, Math.round((pressed ? 0x99 : 0xB8) * opacity)));
            c.drawCircle(mx, my, mr, fill);
        }
        // Thin mossy rim wisp arc
        tmp.set(cx - r * 1.01f, cy - r * 1.01f, cx + r * 1.01f, cy + r * 1.01f);
        stroke.setStrokeWidth(Math.max(1.8f, r * 0.055f));
        stroke.setColor(withAlpha(0x3B5943, Math.round(0xA6 * opacity)));
        c.drawArc(tmp, (float) Math.toDegrees(mossBase) - 24f, 48f, false, stroke);

        // 2. Dried crimson blood smear + organic micro-splatters on opposite rim side
        double bloodBase = mossBase + Math.PI * 0.85;
        stroke.setStrokeWidth(Math.max(2.0f, r * 0.062f));
        stroke.setColor(withAlpha(pressed ? 0xDC2626 : 0x8F181D, Math.round((pressed ? 0xD8 : 0xB8) * opacity)));
        c.drawArc(tmp, (float) Math.toDegrees(bloodBase) - 28f, 56f, false, stroke);

        for (int i = 0; i < 7; i++) {
            double ang = bloodBase + (i - 3.0) * 0.22;
            float dist = r * (0.95f + ((seed * 3 + i * 13) % 12) * 0.016f);
            float bx = cx + (float) Math.cos(ang) * dist;
            float by = cy + (float) Math.sin(ang) * dist;
            float br = r * (0.032f + ((seed + i * 11) % 5) * 0.014f);
            int bloodRgb = (i % 3 == 0) ? 0xB91C1C : 0x701116;
            fill.setColor(withAlpha(bloodRgb, Math.round((pressed ? 0xD4 : 0xB0) * opacity)));
            c.drawCircle(bx, by, br, fill);
        }
        // Tiny downward crimson drip streak clinging to bottom rim edge
        double dripAng = bloodBase + 0.15;
        float dx = cx + (float) Math.cos(dripAng) * r * 0.99f;
        float dy = cy + (float) Math.sin(dripAng) * r * 0.99f;
        stroke.setStrokeWidth(Math.max(1.4f, r * 0.038f));
        stroke.setColor(withAlpha(pressed ? 0xEF4444 : 0x991B1B, Math.round(0xB8 * opacity)));
        c.drawLine(dx, dy, dx, dy + r * 0.14f, stroke);
        fill.setColor(withAlpha(pressed ? 0xEF4444 : 0x991B1B, Math.round(0xC0 * opacity)));
        c.drawCircle(dx, dy + r * 0.15f, r * 0.034f, fill);
    }

    /**
     * Minimalist hollow translucent PS4 circular face button with double-hairline rim,
     * Silent Hill weathered moss & dried-blood rim patina, and crisp vector icons.
     */
    public static void drawMinimalCircle(Canvas c, float cx, float cy, float r,
                                         String mainText, int iconType, int psSymbol,
                                         String subHint, int hintSide,
                                         boolean pressed, boolean selectedForEdit, float opacity) {
        // Subtle outer crimson glow halo when pressed (AAA mobile game feedback)
        if (pressed) {
            fill.setColor(withAlpha(0xEF4444, Math.round(0x2A * opacity)));
            c.drawCircle(cx, cy, r * 1.15f, fill);
            fill.setColor(withAlpha(0xEF4444, Math.round(0x1E * opacity)));
            c.drawCircle(cx, cy, r * 1.07f, fill);
        }

        // Layered weathered obsidian-iron mobile glass disc
        fill.setColor(withAlpha(pressed ? 0x2B0C10 : 0x0B0D12, Math.round((pressed ? 0xD8 : 0xB4) * opacity)));
        c.drawCircle(cx, cy, r, fill);

        // Inner dark metallic bevel shade
        stroke.setStrokeWidth(Math.max(1.6f, r * 0.055f));
        stroke.setColor(withAlpha(0x000000, Math.round(0x55 * opacity)));
        c.drawCircle(cx, cy, r * 0.92f, stroke);

        // Top specular rim arc (tactile 3D mobile button sheen)
        tmp.set(cx - r * 0.86f, cy - r * 0.86f, cx + r * 0.86f, cy + r * 0.86f);
        stroke.setStrokeWidth(Math.max(1.2f, r * 0.044f));
        stroke.setColor(withAlpha(0xFFFFFF, Math.round((pressed ? 0x82 : 0x42) * opacity)));
        c.drawArc(tmp, -155f, 130f, false, stroke);

        // Inner precision ring
        stroke.setStrokeWidth(Math.max(1.0f, r * 0.026f));
        stroke.setColor(withAlpha(pressed ? 0xFCA5A5 : 0xCBD5E1, Math.round((pressed ? 0x88 : 0x38) * opacity)));
        c.drawCircle(cx, cy, r * 0.82f, stroke);

        // Crisp outer border (crimson highlight on press, gold in layout editor)
        stroke.setStrokeWidth(Math.max(1.8f, r * (selectedForEdit ? 0.082f : (pressed ? 0.060f : 0.048f))));
        stroke.setColor(selectedForEdit ? 0xFFFFD43B
                : withAlpha(pressed ? 0xEF4444 : 0xE2E8F0, Math.round((pressed ? 0xFF : 0xC0) * opacity)));
        c.drawCircle(cx, cy, r, stroke);

        // Silent Hill organic moss + dried blood rim accents
        int seed = (mainText != null ? mainText.hashCode() : 17) + iconType * 31;
        drawSilentHillRimGrunge(c, cx, cy, r, Math.abs(seed) + 1, pressed, opacity);

        int fg = withAlpha(pressed ? 0xFFFEE2E2 : 0xFFF8FAFC, Math.round((pressed ? 0xFF : 0xF2) * opacity));
        if (iconType != ICON_NONE) {
            float iconCy = (mainText != null && !mainText.isEmpty()) ? (cy - r * 0.12f) : cy;
            drawActionIcon(c, cx, iconCy, r * 0.42f, iconType, fg);

            if (psSymbol != PS_NONE) {
                int symColor = withAlpha(0xE2E8F0, Math.round((pressed ? 0xFF : 0xB8) * opacity));
                drawPsSymbol(c, cx, cy + r * 0.54f, r * 0.165f, psSymbol, symColor);
            } else if (mainText != null && !mainText.isEmpty()) {
                text.setTypeface(Typeface.create("sans-serif-medium", Typeface.BOLD));
                text.setTextAlign(Paint.Align.CENTER);
                float lts = r * 0.24f;
                text.setTextSize(lts);
                text.setColor(withAlpha(pressed ? 0xFCA5A5 : 0xCBD5E1, Math.round((pressed ? 0xFF : 0xB8) * opacity)));
                c.drawText(mainText, cx, cy + r * 0.64f, text);
            }
        } else {
            text.setTypeface(Typeface.create("sans-serif-medium", Typeface.BOLD));
            text.setTextAlign(Paint.Align.CENTER);
            float ts = r * (mainText.length() > 2 ? 0.48f : 0.68f);
            text.setTextSize(ts);
            text.setColor(fg);
            c.drawText(mainText, cx, cy + ts * 0.35f, text);
        }

        // Sleek dark pill action caption outside the button (-1 left, 0 top, 1 right, 2 bottom)
        if (subHint != null && !subHint.isEmpty()) {
            drawHintPill(c, cx, cy, r, subHint, hintSide, pressed, opacity);
        }
    }

    public static void drawHintPill(Canvas c, float cx, float cy, float r,
                                    String subHint, int hintSide, boolean pressed, float opacity) {
        if (subHint == null || subHint.isEmpty()) return;
        text.setTypeface(Typeface.create("sans-serif-medium", Typeface.BOLD));
        text.setTextAlign(Paint.Align.CENTER);
        float hs = Math.max(10f, r * 0.255f);
        text.setTextSize(hs);
        float tw = text.measureText(subHint);
        float padX = hs * 0.55f;
        float padY = hs * 0.28f;
        float pillW = tw + padX * 2f;
        float pillH = hs + padY * 2f;

        float px, py;
        if (hintSide < 0) {
            px = cx - r * 1.14f - pillW * 0.5f;
            py = cy;
        } else if (hintSide == 1) {
            px = cx + r * 1.14f + pillW * 0.5f;
            py = cy;
        } else if (hintSide == 2) {
            px = cx;
            py = cy + r * 1.16f + pillH * 0.5f;
        } else {
            px = cx;
            py = cy - r * 1.14f - pillH * 0.5f;
        }
        // Clamp pill inside screen bounds so edge labels (e.g. Flashlight) never clip offscreen
        float margin = Math.max(8f, hs * 0.5f);
        int cw = c.getWidth();
        int ch = c.getHeight();
        if (cw > 0) {
            px = Math.max(pillW * 0.5f + margin, Math.min(cw - pillW * 0.5f - margin, px));
        }
        if (ch > 0) {
            py = Math.max(pillH * 0.5f + margin, Math.min(ch - pillH * 0.5f - margin, py));
        }
        tmp.set(px - pillW * 0.5f, py - pillH * 0.5f, px + pillW * 0.5f, py + pillH * 0.5f);
        fill.setColor(withAlpha(pressed ? 0x262116 : 0x0A0E16, Math.round((pressed ? 0x9C : 0x62) * opacity)));
        c.drawRoundRect(tmp, pillH * 0.5f, pillH * 0.5f, fill);
        stroke.setStrokeWidth(Math.max(1f, hs * 0.08f));
        stroke.setColor(withAlpha(pressed ? 0xFEF08A : 0xE2E8F0, Math.round((pressed ? 0xDD : 0x48) * opacity)));
        c.drawRoundRect(tmp, pillH * 0.5f, pillH * 0.5f, stroke);
        text.setColor(withAlpha(pressed ? 0xFFFFFBEB : 0xF1F5F9, Math.round((pressed ? 0xFF : 0xDE) * opacity)));
        c.drawText(subHint, px, py + hs * 0.35f, text);
    }

    /**
     * Crisp vector PS4 geometric symbol (Triangle, Square, Circle, Cross).
     */
    private static void drawPsSymbol(Canvas c, float cx, float cy, float r, int psSymbol, int color) {
        stroke.setColor(color);
        stroke.setStrokeWidth(Math.max(1.5f, r * 0.24f));
        if (psSymbol == PS_TRIANGLE) {
            path.reset();
            path.moveTo(cx, cy - r * 0.92f);
            path.lineTo(cx + r * 0.96f, cy + r * 0.78f);
            path.lineTo(cx - r * 0.96f, cy + r * 0.78f);
            path.close();
            c.drawPath(path, stroke);
        } else if (psSymbol == PS_SQUARE) {
            float hs = r * 0.80f;
            c.drawRect(cx - hs, cy - hs, cx + hs, cy + hs, stroke);
        } else if (psSymbol == PS_CIRCLE) {
            c.drawCircle(cx, cy, r * 0.86f, stroke);
        } else if (psSymbol == PS_CROSS) {
            float d = r * 0.76f;
            c.drawLine(cx - d, cy - d, cx + d, cy + d, stroke);
            c.drawLine(cx + d, cy - d, cx - d, cy + d, stroke);
        }
    }

    /**
     * Minimalist vector fighting icons (outlined wireframe aesthetic matching PS4 minimalist overlay):
     *  - ICON_SHIELD: Tameng / Guard
     *  - ICON_PUNCH:  Tinju / Pukul
     *  - ICON_KICK:   Tendangan / Kick
     *  - ICON_BEAST:  Cakar / Beast
     */
    public static void drawPublicActionIcon(Canvas c, float cx, float cy, float s, int iconType, int color) {
        drawActionIcon(c, cx, cy, s, iconType, color);
    }

    private static void drawActionIcon(Canvas c, float cx, float cy, float s, int iconType, int color) {
        fill.setColor(color);
        stroke.setColor(color);
        if (iconType == ICON_SHIELD) {
            // Minimalist Shield (Guard / Tameng)
            path.reset();
            path.moveTo(cx, cy - s * 0.92f);
            path.lineTo(cx + s * 0.80f, cy - s * 0.58f);
            path.lineTo(cx + s * 0.74f, cy + s * 0.08f);
            path.quadTo(cx + s * 0.58f, cy + s * 0.70f, cx, cy + s * 0.96f);
            path.quadTo(cx - s * 0.58f, cy + s * 0.70f, cx - s * 0.74f, cy + s * 0.08f);
            path.lineTo(cx - s * 0.80f, cy - s * 0.58f);
            path.close();
            stroke.setStrokeWidth(Math.max(1.8f, s * 0.16f));
            c.drawPath(path, stroke);
            stroke.setStrokeWidth(Math.max(1.2f, s * 0.10f));
            c.drawLine(cx, cy - s * 0.66f, cx, cy + s * 0.68f, stroke);
        } else if (iconType == ICON_PUNCH) {
            // Minimalist Wireframe Fist (Pukul / Punch)
            stroke.setStrokeWidth(Math.max(1.8f, s * 0.15f));
            // Main fist body outline
            tmp.set(cx - s * 0.72f, cy - s * 0.56f, cx + s * 0.72f, cy + s * 0.62f);
            c.drawRoundRect(tmp, s * 0.28f, s * 0.28f, stroke);
            // Knuckle finger dividers
            stroke.setStrokeWidth(Math.max(1.3f, s * 0.11f));
            c.drawLine(cx - s * 0.26f, cy - s * 0.54f, cx - s * 0.26f, cy - s * 0.04f, stroke);
            c.drawLine(cx + s * 0.04f, cy - s * 0.54f, cx + s * 0.04f, cy - s * 0.04f, stroke);
            c.drawLine(cx + s * 0.34f, cy - s * 0.54f, cx + s * 0.34f, cy - s * 0.04f, stroke);
            // Folded thumb bar across lower knuckles
            c.drawLine(cx - s * 0.54f, cy + s * 0.10f, cx + s * 0.32f, cy + s * 0.10f, stroke);
            c.drawLine(cx + s * 0.32f, cy + s * 0.10f, cx + s * 0.32f, cy + s * 0.36f, stroke);
        } else if (iconType == ICON_KICK) {
            // Minimalist Martial-Arts Kick (Tendang / Kick)
            stroke.setStrokeWidth(Math.max(2.2f, s * 0.22f));
            path.reset();
            // Leg & boot striking diagonally up-right
            path.moveTo(cx - s * 0.74f, cy + s * 0.58f);
            path.lineTo(cx - s * 0.08f, cy + s * 0.06f);
            path.lineTo(cx + s * 0.72f, cy - s * 0.28f);
            path.lineTo(cx + s * 0.54f, cy - s * 0.62f);
            c.drawPath(path, stroke);
            // Sleek motion impact lines
            stroke.setStrokeWidth(Math.max(1.3f, s * 0.11f));
            c.drawLine(cx - s * 0.56f, cy - s * 0.28f, cx - s * 0.14f, cy - s * 0.42f, stroke);
            c.drawLine(cx - s * 0.30f, cy - s * 0.62f, cx + s * 0.06f, cy - s * 0.68f, stroke);
        } else if (iconType == ICON_BEAST) {
            // Minimalist Outlined Beast Paw (Beast Transform / Attack)
            stroke.setStrokeWidth(Math.max(1.6f, s * 0.14f));
            tmp.set(cx - s * 0.44f, cy + s * 0.02f, cx + s * 0.44f, cy + s * 0.74f);
            c.drawOval(tmp, stroke);
            float tr = s * 0.16f;
            c.drawCircle(cx - s * 0.56f, cy - s * 0.14f, tr, stroke);
            c.drawCircle(cx - s * 0.21f, cy - s * 0.48f, tr * 1.05f, stroke);
            c.drawCircle(cx + s * 0.21f, cy - s * 0.48f, tr * 1.05f, stroke);
            c.drawCircle(cx + s * 0.56f, cy - s * 0.14f, tr, stroke);
        } else if (iconType == ICON_HAND) {
            // Open Interact Hand (Action)
            stroke.setStrokeWidth(Math.max(1.6f, s * 0.14f));
            tmp.set(cx - s * 0.44f, cy - s * 0.04f, cx + s * 0.44f, cy + s * 0.72f);
            c.drawRoundRect(tmp, s * 0.22f, s * 0.22f, stroke);
            c.drawLine(cx - s * 0.32f, cy - s * 0.06f, cx - s * 0.32f, cy - s * 0.62f, stroke);
            c.drawLine(cx - s * 0.08f, cy - s * 0.06f, cx - s * 0.08f, cy - s * 0.78f, stroke);
            c.drawLine(cx + s * 0.16f, cy - s * 0.06f, cx + s * 0.16f, cy - s * 0.72f, stroke);
            c.drawLine(cx + s * 0.38f, cy + s * 0.02f, cx + s * 0.42f, cy - s * 0.48f, stroke);
            c.drawLine(cx - s * 0.44f, cy + s * 0.34f, cx - s * 0.72f, cy + s * 0.04f, stroke);
        } else if (iconType == ICON_FLASHLIGHT) {
            // Tactical Flashlight + Beam Rays
            stroke.setStrokeWidth(Math.max(1.6f, s * 0.15f));
            path.reset();
            path.moveTo(cx - s * 0.68f, cy + s * 0.52f);
            path.lineTo(cx - s * 0.05f, cy - s * 0.12f);
            path.lineTo(cx + s * 0.26f, cy - s * 0.26f);
            path.lineTo(cx + s * 0.44f, cy - s * 0.08f);
            path.lineTo(cx + s * 0.22f, cy + s * 0.20f);
            path.lineTo(cx - s * 0.46f, cy + s * 0.74f);
            path.close();
            c.drawPath(path, stroke);
            stroke.setStrokeWidth(Math.max(1.3f, s * 0.11f));
            c.drawLine(cx + s * 0.36f, cy - s * 0.44f, cx + s * 0.64f, cy - s * 0.72f, stroke);
            c.drawLine(cx + s * 0.54f, cy - s * 0.22f, cx + s * 0.86f, cy - s * 0.32f, stroke);
            c.drawLine(cx + s * 0.48f, cy + s * 0.06f, cx + s * 0.78f, cy + s * 0.12f, stroke);
        } else if (iconType == ICON_SPRINT) {
            // Running Figure / Dash Silhouette
            stroke.setStrokeWidth(Math.max(1.8f, s * 0.16f));
            c.drawCircle(cx + s * 0.22f, cy - s * 0.64f, s * 0.18f, stroke);
            path.reset();
            path.moveTo(cx + s * 0.10f, cy - s * 0.40f);
            path.lineTo(cx - s * 0.10f, cy + s * 0.10f);
            path.lineTo(cx + s * 0.36f, cy + s * 0.34f);
            path.lineTo(cx + s * 0.24f, cy + s * 0.76f);
            c.drawPath(path, stroke);
            path.reset();
            path.moveTo(cx - s * 0.10f, cy + s * 0.10f);
            path.lineTo(cx - s * 0.46f, cy + s * 0.42f);
            path.lineTo(cx - s * 0.66f, cy + s * 0.70f);
            c.drawPath(path, stroke);
            c.drawLine(cx - s * 0.40f, cy - s * 0.16f, cx + s * 0.56f, cy - s * 0.18f, stroke);
        } else if (iconType == ICON_MAP) {
            // Folded Survival Map + X Mark
            stroke.setStrokeWidth(Math.max(1.6f, s * 0.14f));
            path.reset();
            path.moveTo(cx - s * 0.72f, cy - s * 0.46f);
            path.lineTo(cx - s * 0.24f, cy - s * 0.64f);
            path.lineTo(cx + s * 0.24f, cy - s * 0.46f);
            path.lineTo(cx + s * 0.72f, cy - s * 0.64f);
            path.lineTo(cx + s * 0.72f, cy + s * 0.48f);
            path.lineTo(cx + s * 0.24f, cy + s * 0.66f);
            path.lineTo(cx - s * 0.24f, cy + s * 0.48f);
            path.lineTo(cx - s * 0.72f, cy + s * 0.66f);
            path.close();
            c.drawPath(path, stroke);
            c.drawLine(cx - s * 0.24f, cy - s * 0.62f, cx - s * 0.24f, cy + s * 0.46f, stroke);
            c.drawLine(cx + s * 0.24f, cy - s * 0.44f, cx + s * 0.24f, cy + s * 0.64f, stroke);
        } else if (iconType == ICON_CROSSHAIR) {
            // Weapon Aim / Ready Reticle (R2)
            stroke.setStrokeWidth(Math.max(1.6f, s * 0.15f));
            c.drawCircle(cx, cy, s * 0.56f, stroke);
            c.drawCircle(cx, cy, s * 0.14f, fill);
            c.drawLine(cx, cy - s * 0.88f, cx, cy - s * 0.34f, stroke);
            c.drawLine(cx, cy + s * 0.34f, cx, cy + s * 0.88f, stroke);
            c.drawLine(cx - s * 0.88f, cy, cx - s * 0.34f, cy, stroke);
            c.drawLine(cx + s * 0.34f, cy, cx + s * 0.88f, cy, stroke);
        } else if (iconType == ICON_EYE) {
            // Search / Camera Look Eye (L2)
            stroke.setStrokeWidth(Math.max(1.6f, s * 0.15f));
            path.reset();
            path.moveTo(cx - s * 0.82f, cy);
            path.quadTo(cx, cy - s * 0.72f, cx + s * 0.82f, cy);
            path.quadTo(cx, cy + s * 0.72f, cx - s * 0.82f, cy);
            path.close();
            c.drawPath(path, stroke);
            c.drawCircle(cx, cy, s * 0.24f, stroke);
            c.drawCircle(cx, cy, s * 0.10f, fill);
        } else if (iconType == ICON_BAG) {
            // SH4 Equip / Inventory Bag (Y)
            stroke.setStrokeWidth(Math.max(1.6f, s * 0.15f));
            tmp.set(cx - s * 0.64f, cy - s * 0.24f, cx + s * 0.64f, cy + s * 0.66f);
            c.drawRoundRect(tmp, s * 0.16f, s * 0.16f, stroke);
            tmp.set(cx - s * 0.32f, cy - s * 0.66f, cx + s * 0.32f, cy - s * 0.04f);
            c.drawArc(tmp, 180f, 180f, false, stroke);
            c.drawLine(cx - s * 0.60f, cy + s * 0.12f, cx + s * 0.60f, cy + s * 0.12f, stroke);
            c.drawCircle(cx, cy + s * 0.12f, s * 0.11f, fill);
        } else if (iconType == ICON_CANCEL) {
            // SH4 Cancel / Evade Back Arrow (B)
            stroke.setStrokeWidth(Math.max(1.8f, s * 0.17f));
            path.reset();
            path.moveTo(cx - s * 0.12f, cy - s * 0.56f);
            path.lineTo(cx - s * 0.64f, cy - s * 0.10f);
            path.lineTo(cx - s * 0.12f, cy + s * 0.36f);
            c.drawPath(path, stroke);
            path.reset();
            path.moveTo(cx - s * 0.58f, cy - s * 0.10f);
            path.lineTo(cx + s * 0.26f, cy - s * 0.10f);
            path.quadTo(cx + s * 0.68f, cy - s * 0.10f, cx + s * 0.68f, cy + s * 0.34f);
            path.quadTo(cx + s * 0.68f, cy + s * 0.64f, cx + s * 0.24f, cy + s * 0.64f);
            c.drawPath(path, stroke);
        } else if (iconType == ICON_STEP_L || iconType == ICON_STEP_R) {
            // Sidestep Chevron (L1 / R1)
            float dir = (iconType == ICON_STEP_L) ? -1f : 1f;
            stroke.setStrokeWidth(Math.max(1.6f, s * 0.17f));
            path.reset();
            path.moveTo(cx - dir * s * 0.20f, cy - s * 0.52f);
            path.lineTo(cx + dir * s * 0.36f, cy);
            path.lineTo(cx - dir * s * 0.20f, cy + s * 0.52f);
            c.drawPath(path, stroke);
            c.drawLine(cx - dir * s * 0.56f, cy, cx + dir * s * 0.26f, cy, stroke);
        } else if (iconType == ICON_SWORD) {
            // Action-RPG Diagonal Blade & Crossguard (Attack)
            stroke.setStrokeWidth(Math.max(1.8f, s * 0.16f));
            // Blade tip top-right down to hilt bottom-left
            path.reset();
            path.moveTo(cx + s * 0.72f, cy - s * 0.72f);
            path.lineTo(cx + s * 0.36f, cy - s * 0.62f);
            path.lineTo(cx - s * 0.28f, cy + s * 0.04f);
            path.lineTo(cx - s * 0.04f, cy + s * 0.28f);
            path.lineTo(cx + s * 0.62f, cy - s * 0.36f);
            path.close();
            c.drawPath(path, stroke);
            // Crossguard
            stroke.setStrokeWidth(Math.max(2.0f, s * 0.18f));
            c.drawLine(cx - s * 0.44f, cy - s * 0.08f, cx + s * 0.08f, cy + s * 0.44f, stroke);
            // Grip & pommel
            c.drawLine(cx - s * 0.24f, cy + s * 0.24f, cx - s * 0.62f, cy + s * 0.62f, stroke);
            c.drawCircle(cx - s * 0.68f, cy + s * 0.68f, s * 0.11f, fill);
        } else if (iconType == ICON_LEGION) {
            // Action-RPG Four-Point Radiant Crest (Summon / Legion)
            stroke.setStrokeWidth(Math.max(1.6f, s * 0.14f));
            path.reset();
            path.moveTo(cx, cy - s * 0.86f);
            path.quadTo(cx + s * 0.12f, cy - s * 0.12f, cx + s * 0.86f, cy);
            path.quadTo(cx + s * 0.12f, cy + s * 0.12f, cx, cy + s * 0.86f);
            path.quadTo(cx - s * 0.12f, cy + s * 0.12f, cx - s * 0.86f, cy);
            path.quadTo(cx - s * 0.12f, cy - s * 0.12f, cx, cy - s * 0.86f);
            path.close();
            c.drawPath(path, stroke);
            c.drawCircle(cx, cy, s * 0.16f, fill);
        } else if (iconType == ICON_JUMP) {
            // Action-RPG Rising Double-Chevron Wing (Jump / Evade)
            stroke.setStrokeWidth(Math.max(1.8f, s * 0.16f));
            path.reset();
            path.moveTo(cx - s * 0.64f, cy + s * 0.08f);
            path.lineTo(cx, cy - s * 0.56f);
            path.lineTo(cx + s * 0.64f, cy + s * 0.08f);
            c.drawPath(path, stroke);
            path.reset();
            path.moveTo(cx - s * 0.44f, cy + s * 0.56f);
            path.lineTo(cx, cy + s * 0.12f);
            path.lineTo(cx + s * 0.44f, cy + s * 0.56f);
            c.drawPath(path, stroke);
        }
    }

    private static void drawDiamond(Canvas c, float cx, float cy, float r, Paint p) {
        path.reset();
        path.moveTo(cx, cy - r);
        path.lineTo(cx + r, cy);
        path.lineTo(cx, cy + r);
        path.lineTo(cx - r, cy);
        path.close();
        c.drawPath(path, p);
    }

    /**
     * Action-RPG Translucent Frosted Glass Skill Button:
     * Airy see-through dark-obsidian glass disc, delicate double filigree ring, 4 cardinal
     * diamond ornaments, luminous warm-gold press aura, and crisp centered vector icon.
     */
    public static void drawRpgCircle(Canvas c, float cx, float cy, float r,
                                     String mainText, int iconType,
                                     String subHint, int hintSide,
                                     boolean pressed, boolean selectedForEdit, float opacity) {
        drawRpgCircle(c, cx, cy, r, mainText, iconType, null, subHint, hintSide, pressed, selectedForEdit, opacity);
    }

    public static void drawRpgCircle(Canvas c, float cx, float cy, float r,
                                     String mainText, int iconType, RpgIconAtlas atlas,
                                     String subHint, int hintSide,
                                     boolean pressed, boolean selectedForEdit, float opacity) {
        // Warm celestial-gold luminous press halo
        if (pressed) {
            fill.setColor(withAlpha(0xFDE68A, Math.round(0x28 * opacity)));
            c.drawCircle(cx, cy, r * 1.18f, fill);
            fill.setColor(withAlpha(0xFFFFFF, Math.round(0x1E * opacity)));
            c.drawCircle(cx, cy, r * 1.07f, fill);
        }

        // Translucent dark frosted glass disc (clean, never blocks the 3D scene)
        fill.setColor(withAlpha(pressed ? 0x2A2214 : 0x0A0E16, Math.round((pressed ? 0x98 : 0x5E) * opacity)));
        c.drawCircle(cx, cy, r, fill);

        // Soft inner skill-orb radiance behind the VFX icon so it pops unmistakably
        fill.setColor(withAlpha(pressed ? 0xFDE68A : 0xE2E8F0, Math.round((pressed ? 0x2E : 0x14) * opacity)));
        c.drawCircle(cx, cy, r * 0.70f, fill);

        // Subtle top glass crescent reflection
        tmp.set(cx - r * 0.86f, cy - r * 0.86f, cx + r * 0.86f, cy + r * 0.86f);
        stroke.setStrokeWidth(Math.max(1.1f, r * 0.036f));
        stroke.setColor(withAlpha(0xFFFFFF, Math.round((pressed ? 0x7A : 0x3C) * opacity)));
        c.drawArc(tmp, -148f, 116f, false, stroke);

        // Hairline inner RPG filigree ring
        stroke.setStrokeWidth(Math.max(0.9f, r * 0.022f));
        stroke.setColor(withAlpha(pressed ? 0xFDE68A : 0xE2E8F0, Math.round((pressed ? 0xA8 : 0x36) * opacity)));
        c.drawCircle(cx, cy, r * 0.83f, stroke);

        // Crisp outer frosted pearl border (warm gold on press, bright yellow in edit mode)
        stroke.setStrokeWidth(Math.max(1.5f, r * (selectedForEdit ? 0.075f : (pressed ? 0.052f : 0.034f))));
        stroke.setColor(selectedForEdit ? 0xFFFFD43B
                : withAlpha(pressed ? 0xFEF08A : 0xF1F5F9, Math.round((pressed ? 0xFF : 0xAA) * opacity)));
        c.drawCircle(cx, cy, r, stroke);

        // 4 delicate cardinal RPG diamond pips along the outer ring
        float pipR = Math.max(1.8f, r * 0.068f);
        fill.setColor(selectedForEdit ? 0xFFFFD43B
                : withAlpha(pressed ? 0xFEF08A : 0xF8FAFC, Math.round((pressed ? 0xFF : 0xB8) * opacity)));
        drawDiamond(c, cx, cy - r, pipR, fill);
        drawDiamond(c, cx, cy + r, pipR, fill);
        drawDiamond(c, cx - r, cy, pipR, fill);
        drawDiamond(c, cx + r, cy, pipR, fill);

        int fg = withAlpha(pressed ? 0xFFFFFBEB : 0xFFF8FAFC, Math.round((pressed ? 0xFF : 0xEC) * opacity));
        if (iconType != ICON_NONE) {
            float iconCy = (mainText != null && !mainText.isEmpty()) ? (cy - r * 0.04f) : cy;
            boolean drawnBmp = atlas != null && atlas.drawIcon(c, cx, iconCy, r * 0.66f, iconType, pressed, opacity);
            if (!drawnBmp) {
                drawActionIcon(c, cx, iconCy, r * 0.52f, iconType, fg);
            }

            if (mainText != null && !mainText.isEmpty()) {
                text.setTypeface(Typeface.create("sans-serif-medium", Typeface.BOLD));
                text.setTextAlign(Paint.Align.CENTER);
                float lts = r * 0.21f;
                text.setTextSize(lts);
                text.setColor(withAlpha(pressed ? 0xFEF08A : 0xCBD5E1, Math.round((pressed ? 0xFF : 0x9E) * opacity)));
                c.drawText(mainText, cx, cy + r * 0.76f, text);
            }
        } else if (mainText != null && !mainText.isEmpty()) {
            text.setTypeface(Typeface.create("sans-serif-medium", Typeface.BOLD));
            text.setTextAlign(Paint.Align.CENTER);
            float ts = r * (mainText.length() > 2 ? 0.46f : 0.64f);
            text.setTextSize(ts);
            text.setColor(fg);
            c.drawText(mainText, cx, cy + ts * 0.35f, text);
        }

        if (subHint != null && !subHint.isEmpty()) {
            drawHintPill(c, cx, cy, r, subHint, hintSide, pressed, opacity);
        }
    }

    /**
     * Action-RPG Translucent Frosted Glass Shoulder Capsule (L1/L2/R1/R2).
     */
    public static void drawRpgShoulderPill(Canvas c, RectF bounds, String badge, String label, int iconType,
                                           boolean isRightSide, boolean pressed, boolean selectedForEdit, float opacity) {
        drawRpgShoulderPill(c, bounds, badge, label, iconType, null, isRightSide, pressed, selectedForEdit, opacity);
    }

    public static void drawRpgShoulderPill(Canvas c, RectF bounds, String badge, String label, int iconType,
                                           RpgIconAtlas atlas,
                                           boolean isRightSide, boolean pressed, boolean selectedForEdit, float opacity) {
        float h = bounds.height();
        float corner = h * 0.5f;

        if (pressed) {
            tmp.set(bounds.left - h * 0.08f, bounds.top - h * 0.08f, bounds.right + h * 0.08f, bounds.bottom + h * 0.08f);
            fill.setColor(withAlpha(0xFDE68A, Math.round(0x2E * opacity)));
            c.drawRoundRect(tmp, corner * 1.15f, corner * 1.15f, fill);
        }

        fill.setColor(withAlpha(pressed ? 0x262116 : 0x0A0E16, Math.round((pressed ? 0x8C : 0x52) * opacity)));
        c.drawRoundRect(bounds, corner, corner, fill);

        // Top glass highlight line
        stroke.setStrokeWidth(Math.max(1.0f, h * 0.028f));
        stroke.setColor(withAlpha(0xFFFFFF, Math.round((pressed ? 0x72 : 0x34) * opacity)));
        c.drawLine(bounds.left + corner * 0.72f, bounds.top + h * 0.10f,
                   bounds.right - corner * 0.72f, bounds.top + h * 0.10f, stroke);

        // Crisp translucent pearl rim
        stroke.setStrokeWidth(Math.max(1.4f, h * (selectedForEdit ? 0.075f : (pressed ? 0.052f : 0.036f))));
        stroke.setColor(selectedForEdit ? 0xFFFFD43B
                : withAlpha(pressed ? 0xFEF08A : 0xF1F5F9, Math.round((pressed ? 0xFF : 0xA6) * opacity)));
        c.drawRoundRect(bounds, corner, corner, stroke);

        // Subtle RPG diamond pip on outer capsule apex
        float pipX = isRightSide ? bounds.right : bounds.left;
        fill.setColor(selectedForEdit ? 0xFFFFD43B
                : withAlpha(pressed ? 0xFEF08A : 0xF8FAFC, Math.round((pressed ? 0xFF : 0xB0) * opacity)));
        drawDiamond(c, pipX, bounds.centerY(), Math.max(2.0f, h * 0.10f), fill);

        int fg = withAlpha(pressed ? 0xFFFFFBEB : 0xFFF8FAFC, Math.round((pressed ? 0xFF : 0xEC) * opacity));
        String display = (label != null && !label.isEmpty()) ? label : badge;
        if (iconType != ICON_NONE) {
            float iconR = h * 0.30f;
            float iconX = bounds.left + h * 0.56f;
            boolean drawnBmp = atlas != null && atlas.drawIcon(c, iconX, bounds.centerY(), h * 0.42f, iconType, pressed, opacity);
            if (!drawnBmp) {
                drawActionIcon(c, iconX, bounds.centerY(), iconR, iconType, fg);
            }
            text.setTypeface(Typeface.create("sans-serif-medium", Typeface.BOLD));
            text.setTextAlign(Paint.Align.LEFT);
            float lts = h * 0.34f;
            text.setTextSize(lts);
            text.setColor(fg);
            c.drawText(display, iconX + h * 0.48f, bounds.centerY() + lts * 0.35f, text);
            text.setTextAlign(Paint.Align.CENTER);
        } else {
            text.setTypeface(Typeface.create("sans-serif-medium", Typeface.BOLD));
            text.setTextAlign(Paint.Align.CENTER);
            float lts = h * 0.40f;
            text.setTextSize(lts);
            text.setColor(fg);
            c.drawText(display, bounds.centerX(), bounds.centerY() + lts * 0.35f, text);
        }
    }

    /**
     * AAA Mobile tactical shoulder/trigger button (L2 / L1 / R2 / R1) with optional action icon & hint.
     */
    public static void drawMinimalShoulderPill(Canvas c, RectF bounds, String badge, String label,
                                               boolean isTrigger, boolean isRightSide,
                                               boolean pressed, boolean selectedForEdit, float opacity) {
        drawMinimalShoulderPill(c, bounds, badge, label, ICON_NONE, isTrigger, isRightSide, pressed, selectedForEdit, opacity);
    }

    public static void drawMinimalShoulderPill(Canvas c, RectF bounds, String badge, String label, int iconType,
                                               boolean isTrigger, boolean isRightSide,
                                               boolean pressed, boolean selectedForEdit, float opacity) {
        float h = bounds.height();
        float corner = h * 0.5f;

        // Subtle crimson press glow behind tactical shoulder
        if (pressed) {
            tmp.set(bounds.left - h * 0.10f, bounds.top - h * 0.10f, bounds.right + h * 0.10f, bounds.bottom + h * 0.10f);
            fill.setColor(withAlpha(0xEF4444, Math.round(0x3A * opacity)));
            c.drawRoundRect(tmp, corner * 1.15f, corner * 1.15f, fill);
        }

        fill.setColor(withAlpha(pressed ? 0x2B0C10 : 0x0A0D14, Math.round((pressed ? 0xD2 : 0x9A) * opacity)));
        c.drawRoundRect(bounds, corner, corner, fill);

        // Top specular bevel hairline
        stroke.setStrokeWidth(Math.max(1.0f, h * 0.032f));
        stroke.setColor(withAlpha(0xFFFFFF, Math.round((pressed ? 0x7A : 0x36) * opacity)));
        c.drawLine(bounds.left + corner * 0.7f, bounds.top + h * 0.10f,
                   bounds.right - corner * 0.7f, bounds.top + h * 0.10f, stroke);

        stroke.setStrokeWidth(Math.max(1.6f, h * (selectedForEdit ? 0.085f : (pressed ? 0.062f : 0.048f))));
        stroke.setColor(selectedForEdit ? 0xFFFFD43B
                : withAlpha(pressed ? 0xEF4444 : 0xE2E8F0, Math.round((pressed ? 0xFF : 0xB8) * opacity)));
        c.drawRoundRect(bounds, corner, corner, stroke);

        // Subtle Silent Hill moss & dried-blood patina flecks on shoulder capsule ends
        float mossX = isRightSide ? (bounds.left + corner * 0.42f) : (bounds.right - corner * 0.42f);
        fill.setColor(withAlpha(0x3B5943, Math.round(0xA4 * opacity)));
        c.drawCircle(mossX, bounds.top + h * 0.14f, h * 0.085f, fill);
        c.drawCircle(mossX + (isRightSide ? h * 0.10f : -h * 0.10f), bounds.top + h * 0.08f, h * 0.055f, fill);
        float bloodX = isRightSide ? (bounds.right - corner * 0.36f) : (bounds.left + corner * 0.36f);
        fill.setColor(withAlpha(pressed ? 0xDC2626 : 0x8F181D, Math.round(0xB8 * opacity)));
        c.drawCircle(bloodX, bounds.bottom - h * 0.10f, h * 0.075f, fill);
        c.drawCircle(bloodX + (isRightSide ? -h * 0.10f : h * 0.10f), bounds.bottom - h * 0.04f, h * 0.048f, fill);

        int fg = withAlpha(pressed ? 0xFFFEE2E2 : 0xFFF8FAFC, Math.round((pressed ? 0xFF : 0xEE) * opacity));
        if (iconType != ICON_NONE && label != null && !label.isEmpty()) {
            // AAA Mobile pill layout: [Icon] [Action Label] + tiny L2/R2 tag
            float iconR = h * 0.28f;
            float iconX = bounds.left + h * 0.52f;
            drawActionIcon(c, iconX, bounds.centerY(), iconR, iconType, fg);
            text.setTypeface(Typeface.create("sans-serif-medium", Typeface.BOLD));
            text.setTextAlign(Paint.Align.LEFT);
            float lts = h * 0.34f;
            text.setTextSize(lts);
            text.setColor(fg);
            c.drawText(label, iconX + iconR * 1.45f, bounds.centerY() + lts * 0.35f, text);
            text.setTextAlign(Paint.Align.CENTER);
            return;
        }

        if (label == null || label.isEmpty()) {
            if (iconType != ICON_NONE) {
                float iconR = h * 0.25f;
                drawActionIcon(c, bounds.left + h * 0.48f, bounds.centerY(), iconR, iconType, fg);
                float ts = h * 0.38f;
                text.setTypeface(Typeface.create("sans-serif-medium", Typeface.BOLD));
                text.setTextAlign(Paint.Align.LEFT);
                text.setTextSize(ts);
                text.setColor(fg);
                c.drawText(badge, bounds.left + h * 0.86f, bounds.centerY() + ts * 0.35f, text);
                text.setTextAlign(Paint.Align.CENTER);
            } else {
                float ts = h * 0.44f;
                text.setTypeface(Typeface.create("sans-serif-medium", Typeface.BOLD));
                text.setTextAlign(Paint.Align.CENTER);
                text.setTextSize(ts);
                text.setColor(fg);
                c.drawText(badge, bounds.centerX(), bounds.centerY() + ts * 0.35f, text);
            }
            return;
        }

        // Badge + label pill
        float pad = h * 0.16f;
        float bw = Math.max(h * 0.82f, h * 0.38f * badge.length());
        float bh = h - pad * 2f;
        tmp.set(bounds.left + pad, bounds.top + pad, bounds.left + pad + bw, bounds.bottom - pad);
        badgeFill.setColor(withAlpha(pressed ? 0xEF4444 : 0xFFFFFF, Math.round((pressed ? 0xEE : 0xD0) * opacity)));
        c.drawRoundRect(tmp, bh * 0.38f, bh * 0.38f, badgeFill);

        float bts = bh * 0.52f;
        badgeText.setTextSize(bts);
        badgeText.setColor(withAlpha(pressed ? 0xFFFFFF : 0x0D1117, Math.round(0xF5 * opacity)));
        c.drawText(badge, tmp.centerX(), tmp.centerY() + bts * 0.36f, badgeText);

        text.setTypeface(Typeface.create("sans-serif-medium", Typeface.BOLD));
        text.setTextAlign(Paint.Align.LEFT);
        float lts = h * 0.36f;
        text.setTextSize(lts);
        text.setColor(fg);
        c.drawText(label, tmp.right + h * 0.22f, bounds.centerY() + lts * 0.35f, text);
        text.setTextAlign(Paint.Align.CENTER);
    }

    /**
     * Minimalist bottom-center trio of translucent circular icon buttons matching reference UI:
     *   [ — (Select/Back) ]   [ ⚙ (Menu/Settings) ]   [ ▸ (Start) ]
     */
    public static void drawMinimalBottomBar(Canvas c, RectF bounds,
                                            boolean backPressed, boolean menuPressed, boolean startPressed,
                                            boolean selectedForEdit, float opacity) {
        float h = bounds.height();
        float r = h * 0.48f;
        float cy = bounds.centerY();
        float cxMenu = bounds.centerX();
        float gap = r * 2.65f;
        float cxBack = cxMenu - gap;
        float cxStart = cxMenu + gap;

        if (selectedForEdit) {
            stroke.setStrokeWidth(Math.max(1.5f, h * 0.055f));
            stroke.setColor(0xFFFFD43B);
            c.drawRoundRect(bounds, h * 0.5f, h * 0.5f, stroke);
        }

        // 1. Left circle: Back / Select (—)
        drawMiniIconButton(c, cxBack, cy, r, backPressed, opacity);
        stroke.setStrokeWidth(Math.max(1.8f, r * 0.14f));
        stroke.setColor(withAlpha(0xFFFFFF, Math.round((backPressed ? 0xFF : 0xDC) * opacity)));
        c.drawLine(cxBack - r * 0.34f, cy, cxBack + r * 0.34f, cy, stroke);

        // 2. Center circle: Settings / Menu (⚙ minimalist gear)
        drawMiniIconButton(c, cxMenu, cy, r, menuPressed, opacity);
        drawGearIcon(c, cxMenu, cy, r * 0.44f, withAlpha(0xFFFFFF, Math.round((menuPressed ? 0xFF : 0xE6) * opacity)));

        // 3. Right circle: Start (▸ minimalist play triangle)
        drawMiniIconButton(c, cxStart, cy, r, startPressed, opacity);
        path.reset();
        path.moveTo(cxStart - r * 0.22f, cy - r * 0.32f);
        path.lineTo(cxStart + r * 0.34f, cy);
        path.lineTo(cxStart - r * 0.22f, cy + r * 0.32f);
        path.close();
        stroke.setStrokeWidth(Math.max(1.6f, r * 0.12f));
        stroke.setColor(withAlpha(0xFFFFFF, Math.round((startPressed ? 0xFF : 0xE6) * opacity)));
        c.drawPath(path, stroke);
    }

    private static void drawMiniIconButton(Canvas c, float cx, float cy, float r, boolean pressed, float opacity) {
        fill.setColor(withAlpha(pressed ? 0xFFFFFF : 0x090C12, Math.round((pressed ? 0x3C : 0x26) * opacity)));
        c.drawCircle(cx, cy, r, fill);
        stroke.setStrokeWidth(Math.max(1.3f, r * 0.08f));
        stroke.setColor(withAlpha(0xFFFFFF, Math.round((pressed ? 0xFF : 0x8E) * opacity)));
        c.drawCircle(cx, cy, r, stroke);
    }

    private static void drawGearIcon(Canvas c, float cx, float cy, float r, int color) {
        stroke.setColor(color);
        stroke.setStrokeWidth(Math.max(1.5f, r * 0.24f));
        c.drawCircle(cx, cy, r * 0.56f, stroke);
        // 6 crisp minimalist radial gear teeth
        for (int i = 0; i < 6; i++) {
            double ang = i * Math.PI / 3.0;
            float cos = (float) Math.cos(ang), sin = (float) Math.sin(ang);
            c.drawLine(cx + cos * r * 0.66f, cy + sin * r * 0.66f,
                       cx + cos * r * 1.04f, cy + sin * r * 1.04f, stroke);
        }
    }

    /**
     * Sculpted RPG Cross / Four-Leaf Clover ("Daun Semanggi") D-Pad:
     * 4 organic translucent clover-cross petals meeting at pinched inner corners around a
     * recessed center diamond jewel, with per-leaf warm-gold active glow & crisp chevrons.
     */
    public static void drawMinimalDpad(Canvas c, float cx, float cy, float r, int dirMask,
                                       boolean selectedForEdit, float opacity) {
        if (selectedForEdit) {
            stroke.setStrokeWidth(Math.max(1.6f, r * 0.042f));
            stroke.setColor(0xFFFFD43B);
            c.drawCircle(cx, cy, r * 1.06f, stroke);
        }

        // Faint circular compass halo behind the clover cross
        fill.setColor(withAlpha(0x0A0E16, Math.round(0x1C * opacity)));
        c.drawCircle(cx, cy, r * 0.96f, fill);

        float sw = Math.max(1.4f, r * 0.032f);
        drawCloverLeaf(c, cx, cy, r,   0f, (dirMask & 1) != 0, sw, opacity); // UP
        drawCloverLeaf(c, cx, cy, r, 180f, (dirMask & 2) != 0, sw, opacity); // DOWN
        drawCloverLeaf(c, cx, cy, r, 270f, (dirMask & 4) != 0, sw, opacity); // LEFT
        drawCloverLeaf(c, cx, cy, r,  90f, (dirMask & 8) != 0, sw, opacity); // RIGHT

        // Center recessed clover jewel / pivot diamond
        boolean anyActive = dirMask != 0;
        float coreR = r * 0.16f;
        fill.setColor(withAlpha(anyActive ? 0x332B1A : 0x0A0E16, Math.round((anyActive ? 0x86 : 0x58) * opacity)));
        drawDiamond(c, cx, cy, coreR, fill);
        stroke.setStrokeWidth(Math.max(1.1f, r * 0.024f));
        stroke.setColor(withAlpha(anyActive ? 0xFEF08A : 0xE2E8F0, Math.round((anyActive ? 0xEE : 0x7A) * opacity)));
        drawDiamond(c, cx, cy, coreR, stroke);
        fill.setColor(withAlpha(anyActive ? 0xFEF08A : 0xFFFFFF, Math.round((anyActive ? 0xF0 : 0x6A) * opacity)));
        c.drawCircle(cx, cy, r * 0.042f, fill);
    }

    private static void drawCloverLeaf(Canvas c, float cx, float cy, float r, float rotDeg,
                                       boolean active, float sw, float opacity) {
        c.save();
        c.rotate(rotDeg, cx, cy);

        // Sculpted four-leaf clover / ornamental RPG cross petal pointing UP (-Y)
        float waist = r * 0.19f;     // pinched cross waist meeting adjacent leaves
        float lobeW = r * 0.305f;    // lush clover leaf width
        float midY  = r * 0.64f;     // widest bulge height
        float crown = r * 0.99f;     // outer clover lobe apex
        float cleft = r * 0.895f;    // gentle daun semanggi heart-cleft dip at outer tip

        path.reset();
        path.moveTo(cx, cy - r * 0.17f);
        path.lineTo(cx - waist, cy - waist);
        // Smooth outward flare along left edge of leaf
        path.quadTo(cx - lobeW * 0.96f, cy - r * 0.42f, cx - lobeW, cy - midY);
        // Left rounded clover lobe curving into gentle top cleft
        path.quadTo(cx - lobeW * 1.02f, cy - crown, cx - lobeW * 0.34f, cy - crown * 0.985f);
        path.quadTo(cx - lobeW * 0.10f, cy - crown * 0.97f, cx, cy - cleft);
        // Right rounded clover lobe curving down to right shoulder
        path.quadTo(cx + lobeW * 0.10f, cy - crown * 0.97f, cx + lobeW * 0.34f, cy - crown * 0.985f);
        path.quadTo(cx + lobeW * 1.02f, cy - crown, cx + lobeW, cy - midY);
        // Smooth inward taper back to right cross waist
        path.quadTo(cx + lobeW * 0.96f, cy - r * 0.42f, cx + waist, cy - waist);
        path.close();

        // Soft warm-gold outer glow when leaf is active
        if (active) {
            stroke.setStrokeWidth(sw * 2.8f);
            stroke.setColor(withAlpha(0xFDE68A, Math.round(0x36 * opacity)));
            c.drawPath(path, stroke);
        }

        // Translucent frosted clover fill
        fill.setColor(withAlpha(active ? 0xFDE68A : 0x0A0E16, Math.round((active ? 0x4A : 0x44) * opacity)));
        c.drawPath(path, fill);

        // Crisp frosted rim
        stroke.setStrokeWidth(active ? sw * 1.28f : sw);
        stroke.setColor(withAlpha(active ? 0xFEF08A : 0xF1F5F9, Math.round((active ? 0xFF : 0x9C) * opacity)));
        c.drawPath(path, stroke);

        // Subtle inner RPG directional chevron centered inside the clover leaf
        float chevY = cy - r * 0.62f;
        float chevW = r * 0.115f;
        float chevH = r * 0.085f;
        path.reset();
        path.moveTo(cx - chevW, chevY + chevH * 0.5f);
        path.lineTo(cx, chevY - chevH * 0.65f);
        path.lineTo(cx + chevW, chevY + chevH * 0.5f);
        stroke.setStrokeWidth(Math.max(1.3f, r * 0.032f));
        stroke.setColor(withAlpha(active ? 0xFFFFFF : 0xE2E8F0, Math.round((active ? 0xFF : 0x98) * opacity)));
        c.drawPath(path, stroke);

        c.restore();
    }

    /**
     * Ultra-Translucent Action-RPG Analog Stick:
     * Airy see-through outer veil, delicate pearl ring, 4 cardinal RPG diamond ticks,
     * dynamic directional glow arc tracking thumb angle, and frosted translucent glass thumb orb.
     */
    public static void drawMinimalStick(Canvas c, float cx, float cy, float wellR,
                                        float tiltX, float tiltY, String badge, String hint,
                                        boolean active, boolean selectedForEdit, float opacity) {
        // Ultra-translucent open veil so the 3D game world shines right through
        fill.setColor(withAlpha(0x0A0E16, Math.round((active ? 0x2C : 0x16) * opacity)));
        c.drawCircle(cx, cy, wellR, fill);

        // Faint inner concentric reference ring
        stroke.setStrokeWidth(Math.max(0.9f, wellR * 0.014f));
        stroke.setColor(withAlpha(0xFFFFFF, Math.round((active ? 0x2E : 0x18) * opacity)));
        c.drawCircle(cx, cy, wellR * 0.58f, stroke);

        // Delicate thin outer pearl ring
        stroke.setStrokeWidth(Math.max(1.3f, wellR * (selectedForEdit ? 0.052f : (active ? 0.028f : 0.022f))));
        stroke.setColor(selectedForEdit ? 0xFFFFD43B
                : withAlpha(active ? 0xF8FAFC : 0xE2E8F0, Math.round((active ? 0xB8 : 0x6A) * opacity)));
        c.drawCircle(cx, cy, wellR, stroke);

        // 4 tiny RPG cardinal compass diamonds along inner edge
        float tickDist = wellR * 0.84f;
        float tickR = Math.max(2.0f, wellR * 0.044f);
        boolean hiN = active && tiltY < -0.25f;
        boolean hiS = active && tiltY >  0.25f;
        boolean hiW = active && tiltX < -0.25f;
        boolean hiE = active && tiltX >  0.25f;
        fill.setColor(withAlpha(hiN ? 0xFEF08A : 0xFFFFFF, Math.round((hiN ? 0xEE : 0x52) * opacity)));
        drawDiamond(c, cx, cy - tickDist, hiN ? tickR * 1.25f : tickR, fill);
        fill.setColor(withAlpha(hiS ? 0xFEF08A : 0xFFFFFF, Math.round((hiS ? 0xEE : 0x52) * opacity)));
        drawDiamond(c, cx, cy + tickDist, hiS ? tickR * 1.25f : tickR, fill);
        fill.setColor(withAlpha(hiW ? 0xFEF08A : 0xFFFFFF, Math.round((hiW ? 0xEE : 0x52) * opacity)));
        drawDiamond(c, cx - tickDist, cy, hiW ? tickR * 1.25f : tickR, fill);
        fill.setColor(withAlpha(hiE ? 0xFEF08A : 0xFFFFFF, Math.round((hiE ? 0xEE : 0x52) * opacity)));
        drawDiamond(c, cx + tickDist, cy, hiE ? tickR * 1.25f : tickR, fill);

        // Dynamic directional glow arc tracking exact thumb angle
        float mag = (float) Math.hypot(tiltX, tiltY);
        if (active && mag > 0.14f) {
            float deg = (float) Math.toDegrees(Math.atan2(tiltY, tiltX));
            tmp.set(cx - wellR, cy - wellR, cx + wellR, cy + wellR);
            stroke.setStrokeWidth(Math.max(3.6f, wellR * 0.072f));
            stroke.setColor(withAlpha(0xFDE68A, Math.round(0x44 * Math.min(1f, mag) * opacity)));
            c.drawArc(tmp, deg - 36f, 72f, false, stroke);

            stroke.setStrokeWidth(Math.max(1.8f, wellR * 0.036f));
            stroke.setColor(withAlpha(0xFFFBEB, Math.round(0xEE * Math.min(1f, mag) * opacity)));
            c.drawArc(tmp, deg - 28f, 56f, false, stroke);
        }

        // Translucent frosted-glass floating thumb orb (airy, never opaque)
        float capR = wellR * 0.34f;
        float capX = cx + tiltX * wellR * 0.62f;
        float capY = cy + tiltY * wellR * 0.62f;

        if (active) {
            fill.setColor(withAlpha(0xFDE68A, Math.round(0x22 * opacity)));
            c.drawCircle(capX, capY, capR * 1.26f, fill);
        }

        // Translucent frosted glass core
        fill.setColor(withAlpha(active ? 0xFFFBEB : 0xFFFFFF, Math.round((active ? 0x48 : 0x2A) * opacity)));
        c.drawCircle(capX, capY, capR, fill);

        // Crisp translucent outer rim on thumb orb
        stroke.setStrokeWidth(Math.max(1.4f, capR * 0.085f));
        stroke.setColor(withAlpha(active ? 0xFEF08A : 0xFFFFFF, Math.round((active ? 0xF2 : 0xA8) * opacity)));
        c.drawCircle(capX, capY, capR, stroke);

        // Delicate top-left glass specular crescent + soft inner ring
        tmp.set(capX - capR * 0.72f, capY - capR * 0.72f, capX + capR * 0.72f, capY + capR * 0.72f);
        stroke.setStrokeWidth(Math.max(1.0f, capR * 0.055f));
        stroke.setColor(withAlpha(0xFFFFFF, Math.round((active ? 0xB8 : 0x72) * opacity)));
        c.drawArc(tmp, -148f, 82f, false, stroke);

        stroke.setStrokeWidth(Math.max(0.9f, capR * 0.042f));
        stroke.setColor(withAlpha(0xFFFFFF, Math.round((active ? 0x62 : 0x38) * opacity)));
        c.drawCircle(capX, capY, capR * 0.44f, stroke);
    }

    // ---- Minimalist Black & Red Android View Drawables (Settings, HUD, Layout Editor)

    public static GradientDrawable makeGlassPanel(float cornerPx, boolean accent) {
        GradientDrawable gd = new GradientDrawable();
        gd.setColor(accent ? 0xFFDC2626 : 0xF20A0A0D);
        gd.setCornerRadius(cornerPx);
        gd.setStroke(accent ? 0 : 2, accent ? Color.TRANSPARENT : 0x44DC2626);
        return gd;
    }

    public static GradientDrawable makeGlassChip(float cornerPx, boolean selected) {
        GradientDrawable gd = new GradientDrawable();
        gd.setColor(selected ? 0x29DC2626 : 0xE6121216);
        gd.setCornerRadius(cornerPx);
        gd.setStroke(selected ? 2 : 1, selected ? 0xE6EF4444 : 0x1AFFFFFF);
        return gd;
    }

    public static GradientDrawable makeTabPill(float cornerPx, boolean active) {
        GradientDrawable gd = new GradientDrawable();
        gd.setColor(active ? 0xFFDC2626 : 0xCC121216);
        gd.setCornerRadius(cornerPx);
        if (!active) gd.setStroke(1, 0x22FFFFFF);
        return gd;
    }

    public static GradientDrawable makeValueBadge(float cornerPx, boolean activeOn) {
        GradientDrawable gd = new GradientDrawable();
        gd.setColor(activeOn ? 0x2ADC2626 : 0x14FFFFFF);
        gd.setCornerRadius(cornerPx);
        gd.setStroke(1, activeOn ? 0x88EF4444 : 0x1EFFFFFF);
        return gd;
    }

    public static GradientDrawable makeCoverFrame(float cornerPx, boolean focused) {
        GradientDrawable gd = new GradientDrawable();
        gd.setColor(0xFF0E0E12);
        gd.setCornerRadius(cornerPx);
        gd.setStroke(focused ? 4 : 2, focused ? 0xFFEF4444 : 0x2EFFFFFF);
        return gd;
    }

    public static GradientDrawable makeBadgeChip(float cornerPx) {
        GradientDrawable gd = new GradientDrawable();
        gd.setColor(0xFFDC2626);
        gd.setCornerRadius(cornerPx);
        return gd;
    }
}
