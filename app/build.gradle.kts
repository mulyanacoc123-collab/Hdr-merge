plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("com.chaquo.python")
}

val build = System.getenv("GITHUB_RUN_NUMBER")?.toIntOrNull() ?: 0

android {
    namespace = "com.hdrmerge"
    compileSdk = 34

    defaultConfig {
        applicationId = "com.hdrmerge"
        minSdk = 29
        targetSdk = 34
        versionCode = 3700 + build                  // selalu naik tiap build CI
        versionName = "3.7.$build"
        ndk { abiFilters += listOf("arm64-v8a") }          // OnePlus 8 = arm64; keeps the APK small
    }
    signingConfigs {
        getByName("debug") {                        // kunci TETAP di repo privat: APK baru menimpa yang lama tanpa uninstall
            storeFile = file("debug-fixed.p12"); storeType = "pkcs12"
            storePassword = "android"; keyAlias = "androiddebugkey"; keyPassword = "android"
        }
    }
    buildFeatures { compose = true }
    composeOptions { kotlinCompilerExtensionVersion = "1.5.8" }   // matches Kotlin 1.9.22
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
    packaging { resources { excludes += "/META-INF/{AL2.0,LGPL2.1}" } }
}

// Python side (the tested merge + render code lives in src/main/python)
chaquopy {
    defaultConfig {
        version = "3.10"
        buildPython("/usr/bin/python3")
        pip {
            install("numpy==1.26.2")
            install("opencv-python==4.5.1.48")
            install("tifffile==2023.9.26")
        }
    }
}

dependencies {
    implementation(platform("androidx.compose:compose-bom:2024.02.00"))
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.foundation:foundation")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.activity:activity-compose:1.8.2")
    implementation("androidx.lifecycle:lifecycle-viewmodel-ktx:2.7.0")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.7.0")
    implementation("androidx.core:core-ktx:1.12.0")
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.20.0")
    implementation("com.google.ai.edge.litert:litert:1.4.0")   // segmentasi DeepLabV3 (.tflite)      // AI restorasi offline (ONNX Runtime; NNAPI opsional)
}
