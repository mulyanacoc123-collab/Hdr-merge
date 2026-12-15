package com.hdrmerge

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.IBinder
import android.os.PowerManager

/** menjaga proses tetap hidup selama ada pekerjaan; pekerjaannya sendiri tetap berjalan di MainVm/CamCtl */
class ProcService : Service() {
    private var wake: PowerManager.WakeLock? = null
    override fun onBind(i: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        startForeground(Proc.ID, Proc.build(this), ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
        if (intent?.action == Proc.STOP && Proc.idle()) {
            stopForeground(STOP_FOREGROUND_REMOVE); stopSelf()
        } else if (wake == null) {
            wake = (getSystemService(Context.POWER_SERVICE) as PowerManager)
                .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "hdrmerge:proc").apply { acquire(30 * 60 * 1000L) }
        }
        return START_NOT_STICKY
    }

    override fun onDestroy() {
        runCatching { if (wake?.isHeld == true) wake?.release() }
        wake = null
        super.onDestroy()
    }
}

/** dipanggil dari thread utama saja */
object Proc {
    const val ID = 7
    const val STOP = "stop"
    private const val CH = "proc"
    private val tasks = LinkedHashMap<String, Pair<String, Int>>()        // kunci -> (teks, persen; -1 = tak tentu)

    fun idle() = tasks.isEmpty()

    fun build(c: Context): Notification {
        val nm = c.getSystemService(NotificationManager::class.java)
        nm.createNotificationChannel(NotificationChannel(CH, "Proses foto", NotificationManager.IMPORTANCE_LOW))
        val t = tasks.values.lastOrNull()
        val open = PendingIntent.getActivity(c, 0, Intent(c, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP), PendingIntent.FLAG_IMMUTABLE)
        return Notification.Builder(c, CH).setSmallIcon(android.R.drawable.ic_menu_camera).setContentTitle("HDR Merge memproses")
            .setContentText(t?.first ?: "Selesai").setProgress(100, maxOf(t?.second ?: 0, 0), (t?.second ?: -1) < 0)
            .setContentIntent(open).setOngoing(true).setOnlyAlertOnce(true).build()
    }

    fun show(c: Context, key: String, text: String, pct: Int = -1) {
        val v = text to pct
        if (tasks[key] == v) return
        val start = tasks.isEmpty()
        tasks[key] = v
        runCatching {
            if (start) c.startForegroundService(Intent(c, ProcService::class.java))
            else c.getSystemService(NotificationManager::class.java).notify(ID, build(c))
        }
    }

    fun done(c: Context, key: String) {
        if (tasks.remove(key) == null) return
        runCatching {
            if (tasks.isEmpty()) c.startService(Intent(c, ProcService::class.java).setAction(STOP))
            else c.getSystemService(NotificationManager::class.java).notify(ID, build(c))
        }
    }
}
