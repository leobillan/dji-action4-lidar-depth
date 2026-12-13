package com.leobillan.djiaction4lidar;

import android.Manifest;
import android.app.Activity;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Rect;
import android.graphics.RectF;
import android.hardware.Camera;
import android.os.Bundle;
import android.view.Gravity;
import android.view.SurfaceHolder;
import android.view.SurfaceView;
import android.widget.Button;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.TextView;
import android.widget.Toast;

import java.io.IOException;
import java.util.Arrays;
import java.util.List;

@SuppressWarnings("deprecation")
public class MainActivity extends Activity implements Camera.PreviewCallback, SurfaceHolder.Callback {

    private static final int REQ_CAM = 101;
    private Camera camera;
    private SurfaceView hiddenSurface;
    private SurfaceView displaySurface;
    private TextView hudText;

    private int mode = 1; // 1 = LiDAR B&W, 2 = Heatmap, 3 = Color+Depth, 4 = Point Cloud Radar
    private int camIndex = 0;
    private int previewW = 640;
    private int previewH = 480;
    private Bitmap outBitmap;
    private int[] argbBuf;
    private byte[] depthBuf;
    private long lastTs = 0;
    private float fps = 0f;
    private final Paint radarPaint = new Paint(Paint.ANTI_ALIAS_FLAG);

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        FrameLayout root = new FrameLayout(this);
        root.setBackgroundColor(Color.BLACK);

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
        bar.setBackgroundColor(Color.argb(155, 10, 12, 16));
        bar.setPadding(10, 10, 10, 10);

        addModeBtn(bar, "1: LiDAR", 1);
        addModeBtn(bar, "2: Heat", 2);
        addModeBtn(bar, "3: Color", 3);
        addModeBtn(bar, "4: 3D Cloud", 4);

        Button camBtn = new Button(this);
        camBtn.setText("Cam");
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
            Toast.makeText(this, "Single camera only", Toast.LENGTH_SHORT).show();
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
                hudText.setText("No camera detected");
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
            hudText.setText("Camera error: " + e.getMessage());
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

        float minDist = 6.5f;
        for (int y = 0; y < h; y++) {
            int rowOff = y * w;
            int persp = (y * 90) / h;
            for (int x = 0; x < w; x++) {
                int idx = rowOff + x;
                int lum = data[idx] & 0xFF;
                int d = (lum * 165) / 255 + persp;
                if (d > 255) d = 255;
                depthBuf[idx] = (byte) d;
            }
        }

        if (mode == 1) {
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
            for (int i = 0; i < frameSize; i++) {
                argbBuf[i] = infernoColor(depthBuf[i] & 0xFF);
            }
        } else if (mode == 3) {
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
                    int mr = (r * 55 + ((hCol >> 16) & 0xFF) * 45) / 100;
                    int mg = (g * 55 + ((hCol >> 8) & 0xFF) * 45) / 100;
                    int mb = (b * 55 + (hCol & 0xFF) * 45) / 100;
                    argbBuf[idx] = 0xFF000000 | (mr << 16) | (mg << 8) | mb;
                }
            }
        } else {
            // Mode 4: Top-Down Robot LiDAR Point Cloud
            Arrays.fill(argbBuf, 0xFF080A0F);
            float fx = w * 0.55f;
            float cx = w * 0.5f;
            float maxZ = 6.5f;
            float maxX = 3.5f;
            for (int y = h / 4; y < (h * 4) / 5; y += 3) {
                int rowOff = y * w;
                for (int x = 0; x < w; x += 3) {
                    int d = depthBuf[rowOff + x] & 0xFF;
                    float norm = d / 255.0f;
                    float z = 0.40f + (1.0f - norm) * (1.0f - norm) * 6.10f;
                    if (z < minDist) minDist = z;
                    float x3d = (x - cx) * z / fx;
                    int px = (int) ((x3d / maxX) * (w * 0.45f) + w * 0.5f);
                    int py = (int) (h - 24 - (z / maxZ) * (h - 48));
                    if (px >= 1 && px < w - 1 && py >= 1 && py < h - 1) {
                        int col = infernoColor(d);
                        argbBuf[py * w + px] = col;
                        argbBuf[py * w + px + 1] = col;
                    }
                }
            }
        }

        outBitmap.setPixels(argbBuf, 0, w, 0, 0, w, h);
        Canvas canvas = displaySurface.getHolder().lockCanvas();
        if (canvas != null) {
            try {
                canvas.drawBitmap(outBitmap, null, new Rect(0, 0, canvas.getWidth(), canvas.getHeight()), null);
                if (mode == 4) {
                    radarPaint.setStyle(Paint.Style.STROKE);
                    radarPaint.setStrokeWidth(2f);
                    radarPaint.setColor(Color.rgb(45, 60, 85));
                    float ox = canvas.getWidth() * 0.5f;
                    float oy = canvas.getHeight() - 36f;
                    for (int r = 1; r <= 4; r++) {
                        float rx = (r / 3.5f) * (canvas.getWidth() * 0.45f);
                        float ry = (r / 6.5f) * (canvas.getHeight() - 72f);
                        canvas.drawArc(new RectF(ox - rx, oy - ry, ox + rx, oy + ry), 180, 180, false, radarPaint);
                    }
                }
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
        String modeStr = (mode == 1) ? "LiDAR N&B" : (mode == 2 ? "Heatmap" : (mode == 3 ? "Couleur" : String.format("3D Cloud (min %.2fm)", minDist)));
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
