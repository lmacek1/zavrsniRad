package com.example.facerecognition

class User {
    var name: String = String()
    val userEmbeddings = mutableListOf<FloatArray>()
    val userReferenceEmbeddings = mutableListOf<FloatArray>()
}