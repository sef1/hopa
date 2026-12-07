package com.hopa.app

import android.app.Application
import dagger.hilt.android.HiltAndroidApp
import javax.inject.Inject
import com.google.firebase.FirebaseApp
import com.hopa.app.di.AppContainer
import com.hopa.stores.CrashLog
import com.hopa.stores.DiagnosticsLog
import java.io.File
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch

@HiltAndroidApp
class HopaApplication : Application() {
    @Inject lateinit var container: AppContainer

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)

    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        if (level >= android.content.ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW) {
            // A loaded model is hundreds of megabytes; release it before the
            // system kills the process for it. It reloads on the next turn.
            runCatching { container.releaseLocalModel() }
        }
    }

    override fun onCreate() {
        super.onCreate()
        // Debug builds log any disk, network or socket work that lands on the
        // main thread; that is the ANR class this app must not ship.
        if (BuildConfig.DEBUG) {
            android.os.StrictMode.setThreadPolicy(
                android.os.StrictMode.ThreadPolicy.Builder()
                    .detectDiskReads()
                    .detectDiskWrites()
                    .detectNetwork()
                    .penaltyLog()
                    .penaltyListener(
                        java.util.concurrent.Executors.newSingleThreadExecutor(),
                        android.os.StrictMode.OnThreadViolationListener { violation ->
                            DiagnosticsLog.strictMode(
                                violation.stackTrace
                                    .take(4)
                                    .joinToString(" | ") { frame -> frame.toString() },
                            )
                        },
                    )
                    .build(),
            )
        }
        // A crash ends the process, so the last line is written to disk before
        // the default handler dies. The diagnostics screen reads it next start.
        val previousHandler = Thread.getDefaultUncaughtExceptionHandler()
        Thread.setDefaultUncaughtExceptionHandler { thread, error ->
            runCatching {
                CrashLog(File(filesDir, "last-crash.txt")).record(thread.name, error)
            }
            previousHandler?.uncaughtException(thread, error)
        }
        // Seed the shared access state before any screen asks for it. A process
        // started by the accessibility service may not get a fresh ON_RESUME.
        com.hopa.capabilities.accessibility.state.AccessibilityState.refresh(this)
        // Register the floating button with the service bridge. If this process
        // was started by the service, the installer attaches to the live instance.
        container.floatingEntry.install()
        // An approval on disk means the process died while waiting: deny it
        // rather than resurrect a question whose turn is gone.
        scope.launch {
            runCatching { container.pendingApprovals.clearAll() }
            runCatching { container.preloadMaiUiIfConfigured() }
        }
        // A fresh install has no FCM token until something asks for one, and the
        // gateway needs it in device.hello before it can wake this phone.
        if (FirebaseApp.getApps(this).isNotEmpty()) {
            container.appScope.launch { container.backend.loadPushToken() }
        }
    }
}
