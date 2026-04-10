package com.example.onnxdetector

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.net.Uri
import android.os.Bundle
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import com.example.onnxdetector.databinding.ActivityMainBinding
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.BufferedReader
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.min

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private lateinit var ortEnv: OrtEnvironment
    private lateinit var ortSession: OrtSession
    private lateinit var labels: List<String>

    private val inputSize = 640
    private val confThreshold = 0.25f
    private val maxDetectionsToShow = 20

    private val imagePicker = registerForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
        if (uri != null) {
            runInference(uri)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        labels = assets.open("gc10_labels.txt").bufferedReader().use(BufferedReader::readLines)
        ortEnv = OrtEnvironment.getEnvironment()
        val modelBytes = assets.open("model.onnx").use { it.readBytes() }
        ortSession = ortEnv.createSession(modelBytes, OrtSession.SessionOptions())

        binding.pickImageButton.setOnClickListener {
            imagePicker.launch("image/*")
        }

        binding.resultText.text = "Pick an image to run GC10 defect detection."
    }

    private fun runInference(uri: Uri) {
        lifecycleScope.launch {
            binding.resultText.text = "Running..."
            binding.runtimeText.text = ""

            val result = withContext(Dispatchers.Default) {
                contentResolver.openInputStream(uri).use { input ->
                    val bitmap = BitmapFactory.decodeStream(input)
                        ?: error("Could not decode selected image")
                    detect(bitmap)
                }
            }

            binding.imageView.setImageBitmap(result.annotatedBitmap)
            binding.runtimeText.text = "Runtime: %.1f ms".format(result.inferenceMs)
            binding.resultText.text = result.summary
        }
    }

    private fun detect(bitmap: Bitmap): DetectionResult {
        val original = bitmap.copy(Bitmap.Config.ARGB_8888, true)
        val prep = letterbox(original, inputSize)
        val inputName = ortSession.inputNames.iterator().next()
        val shape = longArrayOf(1, 3, inputSize.toLong(), inputSize.toLong())

        val startNs = System.nanoTime()
        val detections = mutableListOf<Detection>()

        OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(prep.tensor), shape).use { inputTensor ->
            ortSession.run(mapOf(inputName to inputTensor)).use { outputs ->
                val raw = outputs[0].value
                val rows = extractDetectionRows(raw)

                for (row in rows) {
                    if (row.size < 6) continue

                    val x1 = row[0]
                    val y1 = row[1]
                    val x2 = row[2]
                    val y2 = row[3]
                    val score = row[4]
                    val classId = row[5].toInt()

                    if (score < confThreshold) continue

                    var mappedX1 = (x1 - prep.padX) / prep.scale
                    var mappedY1 = (y1 - prep.padY) / prep.scale
                    var mappedX2 = (x2 - prep.padX) / prep.scale
                    var mappedY2 = (y2 - prep.padY) / prep.scale

                    mappedX1 = mappedX1.coerceIn(0f, bitmap.width - 1f)
                    mappedY1 = mappedY1.coerceIn(0f, bitmap.height - 1f)
                    mappedX2 = mappedX2.coerceIn(0f, bitmap.width - 1f)
                    mappedY2 = mappedY2.coerceIn(0f, bitmap.height - 1f)

                    if (mappedX2 <= mappedX1 || mappedY2 <= mappedY1) continue

                    detections += Detection(
                        x1 = mappedX1,
                        y1 = mappedY1,
                        x2 = mappedX2,
                        y2 = mappedY2,
                        score = score,
                        classId = classId,
                    )
                }
            }
        }

        val inferenceMs = (System.nanoTime() - startNs) / 1_000_000f
        val kept = detections
            .sortedByDescending { it.score }
            .take(maxDetectionsToShow)

        val annotated = drawDetections(original, kept)
        val summary = if (kept.isEmpty()) {
            "No detections above threshold."
        } else {
            buildString {
                appendLine("Detections: ${kept.size}")
                kept.forEachIndexed { index, det ->
                    val label = labels.getOrNull(det.classId) ?: "class_${det.classId}"
                    appendLine(
                        "%02d. %s  %.2f  [%.0f, %.0f, %.0f, %.0f]".format(
                            index + 1,
                            label,
                            det.score,
                            det.x1,
                            det.y1,
                            det.x2,
                            det.y2,
                        )
                    )
                }
            }.trim()
        }

        return DetectionResult(annotated, inferenceMs, summary)
    }

    private fun extractDetectionRows(raw: Any?): List<FloatArray> {
        return when (raw) {
            is Array<*> -> {
                if (raw.isEmpty()) return emptyList()

                val first = raw[0]
                when (first) {
                    is Array<*> -> {
                        val outer = raw as Array<Array<FloatArray>>
                        outer[0].toList()
                    }
                    is FloatArray -> {
                        @Suppress("UNCHECKED_CAST")
                        (raw as Array<FloatArray>).toList()
                    }
                    else -> emptyList()
                }
            }
            else -> emptyList()
        }
    }

    private fun letterbox(bitmap: Bitmap, size: Int): PreprocessResult {
        val srcW = bitmap.width
        val srcH = bitmap.height
        val scale = min(size.toFloat() / srcW.toFloat(), size.toFloat() / srcH.toFloat())
        val newW = (srcW * scale).toInt()
        val newH = (srcH * scale).toInt()
        val padX = (size - newW) / 2f
        val padY = (size - newH) / 2f

        val resized = Bitmap.createScaledBitmap(bitmap, newW, newH, true)
        val canvasBitmap = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(canvasBitmap)
        canvas.drawColor(Color.rgb(114, 114, 114))
        canvas.drawBitmap(resized, padX, padY, null)

        val tensor = FloatArray(3 * size * size)
        val pixels = IntArray(size * size)
        canvasBitmap.getPixels(pixels, 0, size, 0, 0, size, size)

        var rOffset = 0
        var gOffset = size * size
        var bOffset = 2 * size * size
        for (pixel in pixels) {
            tensor[rOffset++] = Color.red(pixel) / 255f
            tensor[gOffset++] = Color.green(pixel) / 255f
            tensor[bOffset++] = Color.blue(pixel) / 255f
        }

        return PreprocessResult(tensor, scale, padX, padY)
    }

    private fun drawDetections(bitmap: Bitmap, detections: List<Detection>): Bitmap {
        val out = bitmap.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(out)
        val boxPaint = Paint().apply {
            color = Color.GREEN
            style = Paint.Style.STROKE
            strokeWidth = 4f
        }
        val textBgPaint = Paint().apply {
            color = Color.GREEN
            style = Paint.Style.FILL
        }
        val textPaint = Paint().apply {
            color = Color.BLACK
            textSize = 32f
            style = Paint.Style.FILL
            isAntiAlias = true
        }

        detections.forEach { det ->
            canvas.drawRect(det.x1, det.y1, det.x2, det.y2, boxPaint)

            val label = "${labels.getOrNull(det.classId) ?: "class_${det.classId}"} ${"%.2f".format(det.score)}"
            val textWidth = textPaint.measureText(label)
            val textLeft = det.x1
            val textTop = max(0f, det.y1 - 38f)
            val textRight = min(out.width.toFloat(), textLeft + textWidth + 12f)
            val textBottom = textTop + 38f

            canvas.drawRect(textLeft, textTop, textRight, textBottom, textBgPaint)
            canvas.drawText(label, textLeft + 6f, textBottom - 10f, textPaint)
        }
        return out
    }

    override fun onDestroy() {
        super.onDestroy()
        ortSession.close()
        ortEnv.close()
    }
}

data class Detection(
    val x1: Float,
    val y1: Float,
    val x2: Float,
    val y2: Float,
    val score: Float,
    val classId: Int,
)

data class PreprocessResult(
    val tensor: FloatArray,
    val scale: Float,
    val padX: Float,
    val padY: Float,
)

data class DetectionResult(
    val annotatedBitmap: Bitmap,
    val inferenceMs: Float,
    val summary: String,
)
