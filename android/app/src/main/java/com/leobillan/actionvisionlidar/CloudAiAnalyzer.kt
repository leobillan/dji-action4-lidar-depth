package com.leobillan.actionvisionlidar

import android.graphics.Bitmap
import android.graphics.RectF
import android.util.Base64
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.net.HttpURLConnection
import java.net.URL

data class CloudPriceTag(
    val name: String,
    val priceText: String,
    val boxNorm: RectF,
    val confidence: Float
)

object CloudAiAnalyzer {

    fun analyzeRoomFrame(
        bitmap: Bitmap,
        provider: String,
        apiKey: String
    ): Pair<List<CloudPriceTag>, String> {
        if (apiKey.isBlank()) {
            return Pair(emptyList(), "Add Cloud AI key in ✦ AI Settings")
        }

        val scaled = Bitmap.createScaledBitmap(bitmap, 768, 768, true)
        val baos = ByteArrayOutputStream()
        scaled.compress(Bitmap.CompressFormat.JPEG, 82, baos)
        val b64 = Base64.encodeToString(baos.toByteArray(), Base64.NO_WRAP)

        val prompt = """
            Identify all visible products, electronics, 3D printers (e.g. Bambu Lab P2S), monitors, furniture, or objects in this room photo.
            Return ONLY a JSON array of objects with fields:
            - "name": exact brand/model or object name
            - "price": estimated retail price string (e.g. "€799" or "$499")
            - "x": normalized center x (0..1)
            - "y": normalized center y (0..1)
            - "w": normalized width (0..1)
            - "h": normalized height (0..1)
        """.trimIndent()

        return try {
            val rawText = when (provider) {
                "gemini" -> callGemini(apiKey, b64, prompt)
                "openrouter" -> callOpenAICompat(
                    "https://openrouter.ai/api/v1/chat/completions",
                    "openai/gpt-4o-mini",
                    apiKey, b64, prompt
                )
                else -> callOpenAICompat(
                    "https://api.openai.com/v1/chat/completions",
                    "gpt-4o-mini",
                    apiKey, b64, prompt
                )
            }
            val tags = parseJsonTags(rawText)
            Pair(tags, if (tags.isEmpty()) "Cloud AI: No tagged products found" else "✦ Cloud AI: ${tags.size} priced objects")
        } catch (e: Exception) {
            Pair(emptyList(), "Cloud AI error: ${e.message?.take(40)}")
        }
    }

    private fun callOpenAICompat(endpoint: String, model: String, apiKey: String, b64: String, prompt: String): String {
        val body = JSONObject().apply {
            put("model", model)
            put("max_tokens", 700)
            put("messages", JSONArray().put(JSONObject().apply {
                put("role", "user")
                put("content", JSONArray()
                    .put(JSONObject().put("type", "text").put("text", prompt))
                    .put(JSONObject().put("type", "image_url").put("image_url",
                        JSONObject().put("url", "data:image/jpeg;base64,$b64"))))
            }))
        }
        val conn = (URL(endpoint).openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            connectTimeout = 12000
            readTimeout = 20000
            doOutput = true
            setRequestProperty("Authorization", "Bearer $apiKey")
            setRequestProperty("Content-Type", "application/json")
        }
        conn.outputStream.use { it.write(body.toString().toByteArray()) }
        val resp = conn.inputStream.bufferedReader().readText()
        return JSONObject(resp)
            .getJSONArray("choices")
            .getJSONObject(0)
            .getJSONObject("message")
            .getString("content")
    }

    private fun callGemini(apiKey: String, b64: String, prompt: String): String {
        val endpoint = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key=$apiKey"
        val body = JSONObject().apply {
            put("contents", JSONArray().put(JSONObject().apply {
                put("parts", JSONArray()
                    .put(JSONObject().put("text", prompt))
                    .put(JSONObject().put("inline_data", JSONObject()
                        .put("mime_type", "image/jpeg")
                        .put("data", b64))))
            }))
        }
        val conn = (URL(endpoint).openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            connectTimeout = 12000
            readTimeout = 20000
            doOutput = true
            setRequestProperty("Content-Type", "application/json")
        }
        conn.outputStream.use { it.write(body.toString().toByteArray()) }
        val resp = conn.inputStream.bufferedReader().readText()
        return JSONObject(resp)
            .getJSONArray("candidates")
            .getJSONObject(0)
            .getJSONObject("content")
            .getJSONArray("parts")
            .getJSONObject(0)
            .getString("text")
    }

    private fun parseJsonTags(raw: String): List<CloudPriceTag> {
        val start = raw.indexOf('[')
        val end = raw.lastIndexOf(']')
        if (start < 0 || end <= start) return emptyList()
        val arr = JSONArray(raw.substring(start, end + 1))
        val out = ArrayList<CloudPriceTag>()
        for (i in 0 until arr.length()) {
            val o = arr.getJSONObject(i)
            val name = o.optString("name", "Object")
            val price = o.optString("price", "Check price")
            val cx = o.optDouble("x", 0.5).toFloat().coerceIn(0.05f, 0.95f)
            val cy = o.optDouble("y", 0.5).toFloat().coerceIn(0.05f, 0.95f)
            val w = o.optDouble("w", 0.25).toFloat().coerceIn(0.08f, 0.8f)
            val h = o.optDouble("h", 0.25).toFloat().coerceIn(0.08f, 0.8f)
            out.add(CloudPriceTag(
                name = name,
                priceText = price,
                boxNorm = RectF(
                    (cx - w * 0.5f).coerceIn(0f, 1f),
                    (cy - h * 0.5f).coerceIn(0f, 1f),
                    (cx + w * 0.5f).coerceIn(0f, 1f),
                    (cy + h * 0.5f).coerceIn(0f, 1f)
                ),
                confidence = 0.95f
            ))
        }
        return out
    }
}
