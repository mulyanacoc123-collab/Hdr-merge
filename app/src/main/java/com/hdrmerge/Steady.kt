package com.hdrmerge

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import kotlin.math.sqrt

/** HP diam (disandarkan / tripod)? Dari giroskop: rms kecepatan sudut ~0,5 detik terakhir. Dipakai untuk memperpanjang rana dengan aman. */
class Steady(ctx: Context) : SensorEventListener {
    private val sm = ctx.getSystemService(Context.SENSOR_SERVICE) as SensorManager
    private val gyro: Sensor? = sm.getDefaultSensor(Sensor.TYPE_GYROSCOPE)
    private val buf = FloatArray(40)
    private var n = 0
    @Volatile var rms = 9f; private set
    val steady: Boolean get() = n >= buf.size && rms < 0.03f

    fun start() { n = 0; rms = 9f; gyro?.let { sm.registerListener(this, it, SensorManager.SENSOR_DELAY_GAME) } }
    fun stop() { runCatching { sm.unregisterListener(this) } }

    override fun onSensorChanged(e: SensorEvent) {
        val m2 = e.values[0] * e.values[0] + e.values[1] * e.values[1] + e.values[2] * e.values[2]
        buf[n % buf.size] = m2; n++
        if (n >= buf.size) rms = sqrt(buf.sum() / buf.size)
    }
    override fun onAccuracyChanged(s: Sensor?, a: Int) {}
}
