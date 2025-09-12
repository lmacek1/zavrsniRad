package com.example.facerecognition

data class ROCPoint (val threshold: Double, val frr: Double, val far: Double)

fun curveFrrFar(
    targets: List<Int>,
    genuineProbabilities: List<Double>,
    genuineLabel: Int = 0
): List<ROCPoint> {
    val paired = targets.zip(genuineProbabilities).sortedBy { it.second }

    val lenGenuines = paired.count { it.first == genuineLabel }
    val lenSpoofs = paired.size - lenGenuines

    val points = mutableListOf<ROCPoint>()

    var th = 0.0
    var fa = lenSpoofs
    var fr = 0

    points.add(ROCPoint(th, fr.toDouble() / lenGenuines, fa.toDouble() / lenSpoofs))

    for ((label, prob) in paired) {
        if (label == genuineLabel) {
            fr += 1
        } else {
            fa -= 1
        }
        if (prob != th) {
            th = prob
            points.add(ROCPoint(th, fr.toDouble() / lenGenuines, fa.toDouble() / lenSpoofs))
        }
    }

    if (th != 1.0) {
        th = 1.0
        fa = 0
        fr = lenGenuines
        points.add(ROCPoint(th, fr.toDouble() / lenGenuines, fa.toDouble() / lenSpoofs))
    }

    return points
}