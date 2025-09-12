package com.example.facerecognition

import android.graphics.Bitmap
import java.io.*

object PGMparser {

    fun loadPGM(file: File): Bitmap {
        val input = FileInputStream(file)
        val reader = BufferedReader(InputStreamReader(input))
        val format = reader.readLine().trim()

        if (format != "P5") throw IllegalArgumentException("Unsupported format: $format")

        val width = reader.readLine().trim().toInt()
        val height = reader.readLine().trim().toInt()
        val maxVal = reader.readLine().trim().toInt()
        if (maxVal != 255) throw IllegalArgumentException("Only 8-bit PGM supported")

        val rawStream = input.channel.position().let { pos ->
            FileInputStream(file).apply { channel.position(pos) }
        }

        val pixels = ByteArray(width * height)
        rawStream.read(pixels)
        rawStream.close()

        val bmp = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        var i = 0
        for (y in 0 until height) {
            for (x in 0 until width) {
                val gray = pixels[i++].toInt() and 0xFF
                val color = 0xFF shl 24 or (gray shl 16) or (gray shl 8) or gray
                bmp.setPixel(x, y, color)
            }
        }
        return bmp
    }
}
