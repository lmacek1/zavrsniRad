package com.example.facerecognition

import android.util.Log
import java.io.File
import android.content.Context
class Test {
    var threshold = 0f
    fun runFullScaleTest(context: Context, users: List<User>, callback: (embedding: FloatArray, referenceEmbeddings: MutableList<FloatArray>) -> Float) {

        val targets = mutableListOf<Int>()
        val scores = mutableListOf<Double>()
        val FailSafeFile = File(context.getExternalFilesDir(null), "results_failsafe.csv")
        var testCount = 0
        var TP = 0
        var FN = 0
        var FP = 0
        var TN = 0
        var testResult = "AUTENTIFICIRANI,ISPITANI,INDEX SLIKE,SLIČNOST,DOPUŠTEN PRISTUP\n"
        for(user1 in users) {
            for(user2 in users) {
                for(user2Embedding in user2.userEmbeddings) {
                    if(user1.userReferenceEmbeddings.contains(user2Embedding)) continue
                    testCount++

                    val result = callback(user2Embedding, user1.userReferenceEmbeddings)
                    val name1 = user1.name
                    val name2 = user2.name
                    val index2 = user2.userEmbeddings.indexOf(user2Embedding)
                    val auth = result > threshold
                    val test = "$name1,$name2,$index2,$result,$auth\n"
                    testResult += test
                    FailSafeFile.appendText(test)
                    if(user1 == user2) {
                        if (auth) TP++
                        else FN++


                        targets.add(0)
                    } else {
                        if (auth) FP++
                        else TN++

                        targets.add(1)
                    }
                    scores.add(result.toDouble())
                }
            }
        }

        Log.d("Test Results", testResult)

        val csvfile = File(context.getExternalFilesDir(null), "results.csv")
        csvfile.writeText(testResult)


        val rocPoints = curveFrrFar(targets, scores, genuineLabel = 0)
        for (p in rocPoints) {
            Log.d("ROC", "Threshold=${p.threshold}, FAR=${p.far}, FRR=${p.frr}")
        }

        val rocCsv = buildString {
            append("Threshold,FAR,FRR\n")
            for (p in rocPoints) {
                append("${p.threshold},${p.far},${p.frr}\n")
            }
        }
        val rocFile = File(context.getExternalFilesDir(null), "roc_curve.csv")
        rocFile.writeText(rocCsv)


        Log.d("Test Statistics", "Number of ROC points" + targets.size)
        Log.d("Test Statistics", "TP=$TP\nTN=$TN\nFP=$FP\nFN=$FN\nTOTAL=$testCount\n")
    }
}