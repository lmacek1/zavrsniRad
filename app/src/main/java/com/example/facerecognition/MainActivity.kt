package com.example.facerecognition

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.Bundle
import android.util.Log
import androidx.activity.ComponentActivity
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import androidx.core.graphics.scale
import androidx.core.graphics.get
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetectorOptions
import android.widget.ImageView
import com.google.mlkit.vision.face.FaceDetector
import java.io.File

class MainActivity : ComponentActivity() {
    private lateinit var tflite: Interpreter
    private lateinit var detector: FaceDetector

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
       //setContentView(R.layout.activity_main)

        tflite = Interpreter(loadModelFile("facenet.tflite"))
        val options = FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE)
            .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_NONE)
            .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_NONE)
            .build()

        detector = FaceDetection.getClient(options)

        copyDatasetFromAssets()
        val datasetRoot = File(filesDir, "dataset")

        loadDataset(datasetRoot) { users ->
            val tester = Test().apply { threshold = 0.6f }
            tester.runFullScaleTest(this, users) { a, b ->
                similarityAgainstReference(a, b)
            }
        }
    }

    private fun copyDatasetFromAssets() {
        val datasetDir = File(filesDir, "dataset")
        if (!datasetDir.exists()) datasetDir.mkdirs()

        assets.list("dataset")?.forEach { userFolder ->
            val userDir = File(datasetDir, userFolder)
            if (!userDir.exists()) userDir.mkdirs()

            assets.list("dataset/$userFolder")?.forEach { fileName ->
                val outFile = File(userDir, fileName)
                if (!outFile.exists()) {
                    assets.open("dataset/$userFolder/$fileName").use { input ->
                        outFile.outputStream().use { output ->
                            input.copyTo(output)
                        }
                    }
                }
            }
        }
    }

    private fun loadDataset(root: File, onDone: (List<User>) -> Unit) {
        val users = mutableListOf<User>()
        val userDirs = root.listFiles { f -> f.isDirectory }?.toList() ?: emptyList()

        var userIndex = 0
        var processedCount = 0

        fun processNextUser() {
            Log.d("Dataset Loading", "Processing user.")
            if (userIndex >= userDirs.size) {
                Log.d("Dataset Loading", "Processed $userIndex users.")
                onDone(users)
                return
            }

            val userDir = userDirs[userIndex++]
            val user = User().apply { name = userDir.name }
            users.add(user)

            val pgmFiles = userDir.listFiles { f -> f.extension == "pgm" }?.toList() ?: emptyList()
            var fileIndex = 0

            fun processNextFile() {
                Log.d("Dataset Loading", "Processing image.")
                if (fileIndex >= pgmFiles.size) {
                    Log.d("Dataset Loading", "Processed $fileIndex images of user $userIndex.")
                    if (user.userEmbeddings.size > 2) {
                        addReferenceEmbeddingFromUser(listOf(0, 1), user)
                    }
                    processNextUser()
                    return
                }

                val file = pgmFiles[fileIndex++]
                val bmp = PGMparser.loadPGM(file)

                addEmbeddingFromBitmap(bmp, user) {
                    processedCount++
                    Log.d("Dataset Loading", "Processed $processedCount images.")
                    processNextFile()
                }
            }

            processNextFile()
        }

        processNextUser()
    }

    private fun addEmbeddingFromBitmap(bmp: Bitmap, user: User, onDone: () -> Unit = {}) {
        val image = InputImage.fromBitmap(bmp, 0)

        detector.process(image)
            .addOnSuccessListener { faces ->
                if (faces.isNotEmpty()) {
                    val faceBmp = cropFace(bmp, faces[0])
                    user.userEmbeddings.add(getFaceEmbedding(faceBmp))
                    faceBmp.recycle()
                }
                bmp.recycle()
                onDone()
            }
            .addOnFailureListener { e ->
                e.printStackTrace()
                bmp.recycle()
                onDone()
            }
    }
    private fun loadModelFile(modelFile: String): MappedByteBuffer {
        val fileDescriptor = assets.openFd(modelFile)
        val inputStream = FileInputStream(fileDescriptor.fileDescriptor)
        val fileChannel = inputStream.channel
        val startOffset = fileDescriptor.startOffset
        val declaredLength = fileDescriptor.declaredLength
        return fileChannel.map(FileChannel.MapMode.READ_ONLY, startOffset, declaredLength)
    }
    private fun decodeSampledBitmap(resId: Int, reqWidth: Int, reqHeight: Int): Bitmap {
        val options = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeResource(resources, resId, options)

        options.inSampleSize = calculateInSampleSize(options, reqWidth, reqHeight)
        options.inJustDecodeBounds = false

        return BitmapFactory.decodeResource(resources, resId, options)
    }

    private fun calculateInSampleSize(options: BitmapFactory.Options, reqWidth: Int, reqHeight: Int): Int {
        val (height: Int, width: Int) = options.outHeight to options.outWidth
        var inSampleSize = 1

        if (height > reqHeight || width > reqWidth) {
            val halfHeight: Int = height / 2
            val halfWidth: Int = width / 2

            while (halfHeight / inSampleSize >= reqHeight && halfWidth / inSampleSize >= reqWidth) {
                inSampleSize *= 2
            }
        }
        return inSampleSize
    }
    private fun addEmbeddingFromDrawable(resId: Int, user: User, onDone: () -> Unit) {
        val bmp = decodeSampledBitmap(resId, 300, 300)


        val image = InputImage.fromBitmap(bmp, 0)

        detector.process(image)
            .addOnSuccessListener { faces ->
                if (faces.isEmpty()) {
                    return@addOnSuccessListener
                }
                for (face in faces) {
                    val faceBmp = cropFace(bmp, face)

                    //val imageView = findViewById<ImageView>(R.id.imageView)
                    //imageView.setImageBitmap(faceBmp)

                    user.userEmbeddings.add(getFaceEmbedding(faceBmp))
                    faceBmp.recycle()
                    break
                }
                bmp.recycle()
                onDone()
            }
            .addOnFailureListener { e ->
                e.printStackTrace()
                bmp.recycle()
                onDone()
            }
    }

    private fun addReferenceEmbeddingFromUser(indices: List<Int>, user: User) {
        for(index in indices) {
            user.userReferenceEmbeddings.add(user.userEmbeddings[index])
        }
    }

    private fun addEmbeddingsForUser(resIDs: List<Int>, user: User, onAllDone: () -> Unit) {
        var index = 0

        fun processNext() {
            if (index >= resIDs.size) {
                onAllDone()
                return
            }

            val resID = resIDs[index]
            index++

            addEmbeddingFromDrawable(resID, user) {
                processNext()
            }
        }

        processNext()
    }

    private fun getFaceEmbedding(bitmap: Bitmap): FloatArray {
        val resized = bitmap.scale(160, 160)
        val input = Array(1) { Array(160) { Array(160) { FloatArray(3) } } }

        for (y in 0 until 160) {
            for (x in 0 until 160) {
                val px = resized[x, y]
                input[0][y][x][0] = ((px shr 16) and 0xFF) / 127.5f - 1f
                input[0][y][x][1] = ((px shr 8) and 0xFF) / 127.5f - 1f
                input[0][y][x][2] = (px and 0xFF) / 127.5f - 1f
            }
        }

        val embedding = Array(1) { FloatArray(128) }
        tflite.run(input, embedding)
        return embedding[0]
    }

    private fun cropFace(bitmap: Bitmap, face: Face): Bitmap {
        val x = face.boundingBox.left.coerceAtLeast(0)
        val y = face.boundingBox.top.coerceAtLeast(0)
        val width = face.boundingBox.width().coerceAtMost(bitmap.width - x)
        val height = face.boundingBox.height().coerceAtMost(bitmap.height - y)
        return Bitmap.createBitmap(bitmap, x, y, width, height)
    }

    private fun similarityAgainstReference(embedding: FloatArray, referenceEmbeddings: MutableList<FloatArray>): Float {
        var maxSim = 0f
        for(referenceEmbedding in referenceEmbeddings) {
            if (cosineSimilarity(embedding, referenceEmbedding) > maxSim) maxSim = cosineSimilarity(embedding, referenceEmbedding)
        }
        return maxSim
    }

    private fun cosineSimilarity(a: FloatArray, b: FloatArray): Float {
        var dot = 0f
        var normA = 0f
        var normB = 0f
        for (i in a.indices) {
            dot += a[i] * b[i]
            normA += a[i] * a[i]
            normB += b[i] * b[i]
        }
        val similarity = dot / (kotlin.math.sqrt(normA) * kotlin.math.sqrt(normB))
        return similarity
    }
}