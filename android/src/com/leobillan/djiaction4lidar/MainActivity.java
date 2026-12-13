package com.leobillan.djiaction4lidar;

import android.Manifest;
import android.app.Activity;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Rect;
import android.hardware.Camera;
import android.os.Bundle;
import android.view.Gravity;
import android.view.SurfaceHolder;
import android.view.SurfaceView;
import android.view.View;
import android.widget.Button;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.TextView;
import android.widget.Toast;

import java.io.IOException;
import java.util.List;

@SuppressWarnings("deprecation")
public class MainActivity extends Activity implements Camera.PreviewCallback, SurfaceHolder.Callback {

    private static final int REQ_CAM = 101;
    private Camera camera;
    private SurfaceView hiddenSurface;
    private SurfaceView displaySurface;
    private TextView hudText;

    private int mode = 1; // 1 = LiDAR B&W, 2 = Heatmap, 3 = Color+Depth
    private int camIndex = 0;
    private int previewW = 640;
    private int previewH = 480;
    private Bitmap outBitmap;
    private int[] argbBuf;
    private byte[] depthBuf;
    private long lastTs = 0;
    private float fps = 0f;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        FrameLayout root = new FrameLayout(this);
        root.setBackgroundColor(Color.BLACK);

        // 1x1 hidden surface required by legacy Camera1 preview on some devices
        hiddenSurface = new SurfaceView(this);
        hiddenSurface.getHolder().addCallback(this);
        root.addView(hiddenSurface, new FrameLayout.LayoutParams(1, 1));

        displaySurface = new SurfaceView(this);
        root.addView(displaySurface, new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT,
                FrameLayout.LayoutParams.MATCH_PARENT));

        hudText = new TextView(this);
        hudText.setTextColor(Color.rgb(0, 255, 180));
        hudText.setBackgroundColor(Color.argb(160, 0, 0, 0));
        hudText.setTextSize(14f);
        hudText.setPadding(18, 10, 18, 10);
        hudText.setText("DJI Action 4 LiDAR | Initialisation...");
        FrameLayout.LayoutParams hudLp = new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.WRAP_CONTENT,
                FrameLayout.LayoutParams.WRAP_CONTENT,
                Gravity.TOP | Gravity.START);
        hudLp.setMargins(20, 20, 20, 20);
        root.addView(hudText, hudLp);

        LinearLayout bar = new LinearLayout(this);
        bar.setOrientation(LinearLayout.HORIZONTAL);
        bar.setGravity(Gravity.CENTER);
        bar.setBackgroundColor(Color.argb(150, 10, 12, 16));
        bar.setPadding(12, 10, 12, 10);

        addModeBtn(bar, "1: LiDAR N&B", 1);
        addModeBtn(bar, "2: Heatmap", 2);
        addModeBtn(bar, "3: Couleur", 3);

        Button camBtn = new Button(this);
        camBtn.setText("Caméra");
        camBtn.setOnClickListener(v -> switchCamera());
        bar.addView(camBtn);

        FrameLayout.LayoutParams barLp = new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT,
                FrameLayout.LayoutParams.WRAP_CONTENT,
                Gravity.BOTTOM);
        root.addView(bar, barLp);

        setContentView(root);

        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[]{Manifest.permission.CAMERA}, REQ_CAM);
        }
    }

    private void addModeBtn(LinearLayout bar, String title, int targetMode) {
        Button b = new Button(this);
        b.setText(title);
        b.setOnClickListener(v -> mode = targetMode);
        bar.addView(b);
    }

    private void switchCamera() {
        int n = Camera.getNumberOfCameras();
        if (n <= 1) {
            Toast.makeText(this, "Une seule caméra détectée", Toast.LENGTH_SHORT).show();
            return;
        }
        releaseCamera();
        camIndex = (camIndex + 1) % n;
        openCamera(hiddenSurface.getHolder());
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, String[] permissions, int[] grantResults) {
        if (requestCode == REQ_CAM && grantResults.length > 0 && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
            openCamera(hiddenSurface.getHolder());
        }
    }

    @Override
    public void surfaceCreated(SurfaceHolder holder) {
        if (checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            openCamera(holder);
        }
    }

    @Override
    public void surfaceChanged(SurfaceHolder holder, int format, int width, int height) {}

    @Override
    public void surfaceDestroyed(SurfaceHolder holder) {
        releaseCamera();
    }

    private void openCamera(SurfaceHolder holder) {
        try {
            int n = Camera.getNumberOfCameras();
            if (n == 0) {
                hudText.setText("Aucune caméra détectée");
                return;
            }
            if (camIndex >= n) camIndex = 0;
            camera = Camera.open(camIndex);
            Camera.Parameters params = camera.getParameters();
            List<Camera.Size> sizes = params.getSupportedPreviewSizes();
            Camera.Size best = sizes.get(0);
            for (Camera.Size s : sizes) {
                if (s.width <= 640 && s.width >= best.width) best = s;
            }
            previewW = best.width;
            previewH = best.height;
            params.setPreviewSize(previewW, previewH);
            camera.setParameters(params);

            argbBuf = new int[previewW * previewH];
            depthBuf = new byte[previewW * previewH];
            outBitmap = Bitmap.createBitmap(previewW, previewH, Bitmap.Config.ARGB_8888);

            camera.setPreviewDisplay(holder);
            camera.setPreviewCallback(this);
            camera.startPreview();
        } catch (IOException | RuntimeException e) {
            hudText.setText("Erreur caméra: " + e.getMessage());
        }
    }

    private void releaseCamera() {
        if (camera != null) {
            camera.setPreviewCallback(null);
            camera.stopPreview();
            camera.release();
            camera = null;
        }
    }

    @Override
    public void onPreviewFrame(byte[] data, Camera cam) {
        if (data == null || outBitmap == null) return;
        int w = previewW;
        int h = previewH;
        int frameSize = w * h;

        // Compute fast edge-aware pseudo-depth map from Y plane + vertical perspective prior
        for (int y = 0; y < h; y++) {
            int rowOff = y * w;
            int persp = (y * 90) / h; // lower pixels tend to be closer
            for (int x = 0; x < w; x++) {
                int idx = rowOff + x;
                int lum = data[idx] & 0xFF;
                int d = (lum * 165) / 255 + persp;
                if (d > 255) d = 255;
                depthBuf[idx] = (byte) d;
            }
        }

        if (mode == 1) {
            // LiDAR B&W with iso-depth contours & 24px scan grid
            for (int y = 0; y < h; y++) {
                int rowOff = y * w;
                boolean gridY = (y % 24 == 0);
                for (int x = 0; x < w; x++) {
                    int idx = rowOff + x;
                    int d = depthBuf[idx] & 0xFF;
                    boolean contour = false;
                    if (x > 0 && y > 0) {
                        int b = d / 24;
                        if (b != ((depthBuf[idx - 1] & 0xFF) / 24) || b != ((depthBuf[idx - w] & 0xFF) / 24)) {
                            contour = true;
                        }
                    }
                    if (contour) {
                        argbBuf[idx] = 0xFFFFFFFF;
                    } else {
                        int v = (gridY || (x % 24 == 0)) ? (d * 3) / 4 : d;
                        argbBuf[idx] = 0xFF000000 | (v << 16) | (v << 8) | v;
                    }
                }
            }
        } else if (mode == 2) {
            // Inferno-style Heatmap
            for (int i = 0; i < frameSize; i++) {
                int d = depthBuf[i] & 0xFF;
                argbBuf[i] = infernoColor(d);
            }
        } else {
            // Color + Depth blend (NV21 YUV -> RGB blended with Heatmap)
            for (int y = 0; y < h; y++) {
                int rowOff = y * w;
                int uvRow = frameSize + (y >> 1) * w;
                for (int x = 0; x < w; x++) {
                    int idx = rowOff + x;
                    int yVal = (data[idx] & 0xFF);
                    int uvIdx = uvRow + (x & ~1);
                    int vVal = (data[uvIdx] & 0xFF) - 128;
                    int uVal = (data[uvIdx + 1] & 0xFF) - 128;

                    int r = clamp((int) (yVal + 1.370705f * vVal));
                    int g = clamp((int) (yVal - 0.337633f * uVal - 0.698001f * vVal));
                    int b = clamp((int) (yVal + 1.732446f * uVal));

                    int hCol = infernoColor(depthBuf[idx] & 0xFF);
                    int hr = (hCol >> 16) & 0xFF;
                    int hg = (hCol >> 8) & 0xFF;
                    int hb = hCol & 0xFF;

                    int mr = (r * 55 + hr * 45) / 100;
                    int mg = (g * 55 + hg * 45) / 100;
                    int mb = (b * 55 + hb * 45) / 100;
                    argbBuf[idx] = 0xFF000000 | (mr << 16) | (mg << 8) | mb;
                }
            }
        }

        outBitmap.setPixels(argbBuf, 0, w, 0, 0, w, h);
        Canvas canvas = displaySurface.getHolder().lockCanvas();
        if (canvas != null) {
            try {
                canvas.drawBitmap(outBitmap, null, new Rect(0, 0, canvas.getWidth(), canvas.getHeight()), null);
            } finally {
                displaySurface.getHolder().unlockCanvasAndPost(canvas);
            }
        }

        long now = System.currentTimeMillis();
        if (lastTs > 0) {
            float dt = (now - lastTs) / 1000f;
            if (dt > 0) fps = 0.85f * fps + 0.15f * (1f / dt);
        }
        lastTs = now;
        String modeStr = (mode == 1) ? "LiDAR N&B" : (mode == 2 ? "Heatmap" : "Couleur+Profondeur");
        hudText.setText(String.format("%s | %.1f FPS | Cam %d", modeStr, fps, camIndex));
    }

    private static int clamp(int v) {
        return v < 0 ? 0 : (v > 255 ? 255 : v);
    }

    private static int infernoColor(int v) {
        int r, g, b;
        if (v < 64) {
            r = v * 2;
            g = 0;
            b = v * 3;
        } else if (v < 128) {
            int t = v - 64;
            r = 128 + t * 2;
            g = t / 2;
            b = 192 - t * 2;
        } else if (v < 192) {
            int t = v - 128;
            r = 255;
            g = 32 + t * 3;
            b = Math.max(0, 64 - t);
        } else {
            int t = v - 192;
            r = 255;
            g = Math.min(255, 224 + t / 2);
            b = t * 4;
        }
        return 0xFF000000 | (clamp(r) << 16) | (clamp(g) << 8) | clamp(b);
    }
}
