package com.shcollection.port;

import android.content.Context;
import android.content.res.AssetManager;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Canvas;
import android.graphics.ColorFilter;
import android.graphics.LightingColorFilter;
import android.graphics.Paint;
import android.graphics.RectF;

import java.io.InputStream;

/**
 * Lazy-loaded O(1) bitmap atlas for the HD Action-RPG touch control icons
 * bundled under android/src/main/assets/rpg_icons/.
 * Zero allocations during onDraw().
 */
public final class RpgIconAtlas {
    private static final String ASSET_DIR = "rpg_icons/";
    private static final int MAX_ICONS = 18;

    private final Bitmap[] icons = new Bitmap[MAX_ICONS];
    private boolean loaded = false;

    private final Paint bmpPaint = new Paint(Paint.ANTI_ALIAS_FLAG | Paint.FILTER_BITMAP_FLAG);
    private final RectF dst = new RectF();
    private final ColorFilter pressedGoldFilter = new LightingColorFilter(0xFFFFF8DC, 0x00241A00);

    public void ensureLoaded(Context ctx) {
        if (loaded || ctx == null) return;
        loaded = true;
        AssetManager am = ctx.getAssets();
        icons[LiquidGlassTheme.ICON_SHIELD]     = loadBmp(am, "rpg_shield.png");
        icons[LiquidGlassTheme.ICON_BEAST]      = loadBmp(am, "rpg_beast.png");
        icons[LiquidGlassTheme.ICON_HAND]       = loadBmp(am, "rpg_hand.png");
        icons[LiquidGlassTheme.ICON_FLASHLIGHT] = loadBmp(am, "rpg_flashlight.png");
        icons[LiquidGlassTheme.ICON_SPRINT]     = loadBmp(am, "rpg_sprint.png");
        icons[LiquidGlassTheme.ICON_MAP]        = loadBmp(am, "rpg_map.png");
        icons[LiquidGlassTheme.ICON_CROSSHAIR]  = loadBmp(am, "rpg_crosshair.png");
        icons[LiquidGlassTheme.ICON_EYE]        = loadBmp(am, "rpg_eye.png");
        icons[LiquidGlassTheme.ICON_BAG]        = loadBmp(am, "rpg_bag.png");
        icons[LiquidGlassTheme.ICON_CANCEL]     = loadBmp(am, "rpg_cancel.png");
        icons[LiquidGlassTheme.ICON_STEP_L]     = loadBmp(am, "rpg_step_l.png");
        icons[LiquidGlassTheme.ICON_STEP_R]     = loadBmp(am, "rpg_step_r.png");
        icons[LiquidGlassTheme.ICON_SWORD]      = loadBmp(am, "rpg_sword.png");
        icons[LiquidGlassTheme.ICON_LEGION]     = loadBmp(am, "rpg_legion.png");
        icons[LiquidGlassTheme.ICON_JUMP]       = loadBmp(am, "rpg_jump.png");
    }

    private static Bitmap loadBmp(AssetManager am, String name) {
        try (InputStream in = am.open(ASSET_DIR + name)) {
            BitmapFactory.Options opts = new BitmapFactory.Options();
            opts.inPreferredConfig = Bitmap.Config.ARGB_8888;
            return BitmapFactory.decodeStream(in, null, opts);
        } catch (Exception ignored) {
            return null;
        }
    }

    public boolean drawIcon(Canvas c, float cx, float cy, float halfSize,
                            int iconType, boolean pressed, float opacity) {
        if (iconType <= 0 || iconType >= MAX_ICONS) return false;
        Bitmap bmp = icons[iconType];
        if (bmp == null || bmp.isRecycled()) return false;

        dst.set(cx - halfSize, cy - halfSize, cx + halfSize, cy + halfSize);
        int alpha = Math.max(24, Math.min(255, Math.round((pressed ? 255f : 238f) * opacity)));
        bmpPaint.setAlpha(alpha);
        bmpPaint.setColorFilter(pressed ? pressedGoldFilter : null);
        c.drawBitmap(bmp, null, dst, bmpPaint);
        bmpPaint.setColorFilter(null);
        return true;
    }
}
