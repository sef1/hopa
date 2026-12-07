package com.hopa.app.di

import android.content.Context
import dagger.hilt.android.qualifiers.ApplicationContext
import javax.inject.Inject
import javax.inject.Singleton
import android.os.Build
import com.google.firebase.FirebaseApp
import com.hopa.agent.action.ActionExecutor
import com.hopa.agent.action.ApprovalPolicy
import com.hopa.agent.decision.DecisionRuntime
import com.hopa.app.BuildConfig
import com.hopa.app.link.push.PushTokenFetch
import com.hopa.app.link.push.FirebaseToken
import com.hopa.app.link.session.BackendLaunchName
import com.hopa.app.link.sync.BackendSync
import com.hopa.app.link.sync.LiveSyncTrigger
import com.hopa.app.link.sync.SyncOutcome
import com.hopa.app.link.sync.SyncOwner
import com.hopa.app.link.sync.SyncOwnership
import com.hopa.app.link.sync.SyncedConversationStore
import com.hopa.app.link.remote.ProcessedTaskStore
import com.hopa.app.link.remote.ReceivedFileOffer
import com.hopa.app.link.remote.RemoteFileReceiver
import com.hopa.app.link.remote.RemoteRunRequest
import com.hopa.app.link.remote.RemoteTaskRunner
import com.hopa.app.link.session.BackendSession
import com.hopa.app.overlay.FloatingEntryInstaller
import com.hopa.app.overlay.OverlayDeps
import com.hopa.app.runtime.RemoteRuns
import com.hopa.app.service.AppVisibility
import com.hopa.app.service.Notifier
import com.hopa.app.service.PairingService
import com.hopa.app.service.RunService
import com.hopa.app.service.ScreenCaptureRequester
import com.hopa.app.service.ScreenCaptureService
import com.hopa.approval.UiApprovalGateway
import com.hopa.capabilities.accessibility.tree.AccessibilityDevice
import com.hopa.capabilities.system.AndroidClock
import com.hopa.capabilities.system.AndroidPackageCatalog
import com.hopa.capabilities.system.AndroidSystemPort
import com.hopa.contracts.model.ModelPort
import com.hopa.contracts.ports.DevicePort
import com.hopa.data.database.HopaDatabase
import com.hopa.data.store.DataStoreSettingsRepository
import com.hopa.data.store.DbConversationStore
import com.hopa.data.store.DbDecisionVoteSink
import com.hopa.data.store.DbRunRecorder
import com.hopa.data.store.KeystoreSecretStore
import com.hopa.decision.ActionClass
import com.hopa.decision.DecisionCoordinator
import com.hopa.decision.DecisionMode
import com.hopa.decision.DecisionRegistry
import com.hopa.decision.DecisionSelector
import com.hopa.decision.LayerMetadata
import com.hopa.decision.classifier.IntentClassifier
import com.hopa.decision.graph.GraphCatalog
import com.hopa.decision.graph.GraphStepSource
import com.hopa.decision.graph.HandGraphSource
import com.hopa.decision.laix.LaixDecisionLayer
import com.hopa.decision.rules.RulesDecisionLayer
import com.hopa.feature.capabilities.CapabilitiesDependencies
import com.hopa.feature.conversations.ChatSyncOutcome
import com.hopa.feature.chat.ChatDependencies
import com.hopa.feature.conversations.ConversationsDependencies
import com.hopa.feature.easy.EasyDependencies
import com.hopa.feature.history.ActivityDependencies
import com.hopa.feature.history.HistoryDependencies
import com.hopa.feature.history.RecipesDependencies
import com.hopa.feature.launchpad.LaunchpadDependencies
import com.hopa.feature.memory.MemoryDependencies
import com.hopa.feature.power.PowerDependencies
import com.hopa.feature.profiles.ProfilesDependencies
import com.hopa.feature.runs.RunsDependencies
import com.hopa.feature.settings.PairingDependencies
import com.hopa.feature.settings.SettingsDependencies
import com.hopa.feature.settings.SurfaceDependencies
import com.hopa.feature.execution.ExecutionDependencies
import com.hopa.feature.skills.SkillsDependencies
import com.hopa.feature.usage.UsageDependencies
import com.hopa.inference.choice.ProviderChoiceRules
import com.hopa.inference.client.ModelFactory
import com.hopa.observation.source.ScreenSourceDevice
import com.hopa.runlog.record.RunRecordFactory
import com.hopa.stores.AppSettings
import com.hopa.stores.ConversationStore
import com.hopa.stores.SettingsRepository
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch
import okhttp3.OkHttpClient

@Singleton
class AppContainer @Inject constructor(@ApplicationContext context: Context) : ChatDependencies, ConversationsDependencies,
    ActivityDependencies, MemoryDependencies, SkillsDependencies, UsageDependencies,
    SettingsDependencies, PairingDependencies, SurfaceDependencies, ProfilesDependencies,
    HistoryDependencies, RecipesDependencies, RunsDependencies,
    EasyDependencies, PowerDependencies, LaunchpadDependencies, CapabilitiesDependencies,
    ExecutionDependencies, LocalModelHost {
    override val context: Context = context.applicationContext

    /** The floating button's one installer: window, controller and hidden flag. */
    val floatingEntry: FloatingEntryInstaller by lazy {
        FloatingEntryInstaller(
            context,
            { OverlayDeps.from(this) },
            { com.hopa.app.overlay.GuideDeps.from(this) },
        )
    }

    override val floatingHidden: StateFlow<Boolean>
        get() = floatingEntry.hidden

    override fun setFloatingHidden(hidden: Boolean) {
        floatingEntry.setHidden(hidden)
    }

    init {
        // One persisted grant store for this process; the action path reads it
        // per call so a revoke takes effect on the next step.
        com.hopa.catalog.registry.Grants.store =
            com.hopa.catalog.registry.GrantStore(java.io.File(context.filesDir, "grants.json"))
    }

    /** Today's opted-in notifications for the digest; the body is never stored. */
    override val notifications = com.hopa.stores.NotificationDigest(
        java.io.File(context.filesDir, "notifications.json"),
    )

    /** The latest read-only comparisons the table shows. */
    override val comparisons = com.hopa.stores.ComparisonStore(
        java.io.File(context.filesDir, "comparisons.json"),
    )

    /** Providers ship in the APK; a debug build may point at a local sandbox. */
    private val bundledProviders: String = runCatching {
        context.assets.open("providers.json").bufferedReader().use { it.readText() }
    }.getOrDefault("")

    override val oauthProviders = com.hopa.stores.OAuthProviderStore(
        file = java.io.File(context.filesDir, "providers.json"),
        bundled = bundledProviders,
        allowFile = BuildConfig.DEBUG,
    )

    override val linkedAccounts = com.hopa.stores.LinkedAccountStore(
        java.io.File(context.filesDir, "linked-accounts.json"),
    )

    private val oauthTokenClient = com.hopa.app.link.oauth.OAuthTokenClient()

    val oauth = com.hopa.app.link.oauth.OAuthFlow(
        providers = oauthProviders,
        accounts = linkedAccounts,
        tokens = com.hopa.stores.OAuthTokenStore(KeystoreSecretStore(context)),
        exchange = oauthTokenClient::exchange,
        revoke = oauthTokenClient::revoke,
        onLinked = { provider, scopes ->
            // The linked account and the visible grant are one consent: a
            // revoke in Connected apps refuses the next provider call.
            com.hopa.catalog.registry.Grants.store?.grant(provider.app, scopes)
        },
    )

    /** Per-turn and per-day provider call caps, shown on Connected apps. */
    override val providerCallBudget = com.hopa.stores.ProviderCallBudget(
        java.io.File(context.filesDir, "provider-calls.json"),
    )

    /** Per-turn and per-day token caps; the daily count is persisted. */
    val tokenBudget = com.hopa.stores.TokenBudget(
        java.io.File(context.filesDir, "token-budget.txt"),
    )

    /** Calls one documented provider operation; the token stays in the keystore. */
    val providerCalls = com.hopa.app.link.provider.ProviderCallClient(
        providers = oauthProviders,
        accounts = linkedAccounts,
        tokens = com.hopa.stores.OAuthTokenStore(KeystoreSecretStore(context)),
        refreshToken = oauthTokenClient::refresh,
        grants = { com.hopa.catalog.registry.Grants.store },
        allowSandbox = BuildConfig.DEBUG,
        budget = providerCallBudget,
    )

    override val oauthLink: com.hopa.feature.capabilities.OAuthLinkPort =
        object : com.hopa.feature.capabilities.OAuthLinkPort {
            override fun start(providerId: String): String? = oauth.start(providerId)

            override suspend fun unlink(providerId: String) = oauth.unlink(providerId)
        }

    private val comparisonPort = object : com.hopa.contracts.turn.ComparisonPort {
        override fun show(rows: List<com.hopa.contracts.turn.ComparisonRow>) {
            comparisons.save("", rows)
        }
    }

    /** The persisted grants the Connected apps screen reads and revokes. */
    override val grants: com.hopa.catalog.registry.GrantStore
        get() = requireNotNull(com.hopa.catalog.registry.Grants.store)

    /** Sends a notification's own action; the live PendingIntent never leaves memory. */
    override val notificationActions: com.hopa.feature.capabilities.NotificationActionPort =
        com.hopa.app.notifications.AndroidNotificationActions(context)
    override val localModels: com.hopa.engine.llama.LocalModelStore =
        com.hopa.engine.llama.AndroidLocalModelStore(context)

    /** The optional tree ranker's weights and download state. */
    override val treeRanker: com.hopa.mmbert.MmBertInstaller =
        com.hopa.mmbert.MmBertInstaller(context)

    @Volatile
    private var treeScorerCache: com.hopa.contracts.model.ActionScorer? = null

    /** Structured JSONL runtime & response telemetry across all models. */
    val modelTelemetry: com.hopa.runlog.telemetry.JsonlModelTelemetryLogger by lazy {
        val cfg = maiUiConfig()
        com.hopa.runlog.telemetry.JsonlModelTelemetryLogger(
            file = java.io.File(context.filesDir, "telemetry/model_calls.jsonl"),
            redactSensitiveText = cfg.redactTelemetryText,
            redactTypedPayloads = cfg.redactTypedPayloads,
            onLine = { line -> android.util.Log.i("HopaTelemetry", line) },
        )
    }

    val modelCallTimer: com.hopa.runlog.telemetry.ModelCallTimer by lazy {
        com.hopa.runlog.telemetry.ModelCallTimer(
            sink = modelTelemetry,
            clock = com.hopa.contracts.telemetry.MonotonicClock {
                android.os.SystemClock.elapsedRealtimeNanos()
            },
        )
    }

    fun maiUiConfig(): com.hopa.agent.decision.vlm.MaiUiConfig =
        com.hopa.engine.llama.MaiUiConfigLoader.load(context)

    /**
     * The tree ranker, opened on first use and kept for the process.
     *
     * It is intentionally lazy and swallow-on-failure: a missing or broken file
     * means the phone simply has no tree rung, not a crash in the loop.
     */
    fun treeScorer(): com.hopa.contracts.model.ActionScorer? {
        val file = com.hopa.mmbert.MmBertModel.file(context)
        treeScorerCache?.let { return it }
        if (!file.isFile) return null
        return synchronized(this) {
            treeScorerCache ?: runCatching {
                val started = android.os.SystemClock.elapsedRealtimeNanos()
                val raw = com.hopa.mmbert.MmBertScorer.open(context, file)
                val openedMs = (android.os.SystemClock.elapsedRealtimeNanos() - started) / 1_000_000.0
                android.util.Log.i("HopaTree", "ranker opened in ${"%.2f".format(openedMs)} ms")
                com.hopa.runlog.telemetry.TimedActionScorer(
                    delegate = raw,
                    timer = modelCallTimer,
                    modelName = "mmbert-small-ui-scorer",
                    // Published ONNX ranker asset is FP32; the wrapper labels the deployed artifact without graph introspection.
                    quantization = "fp32",
                    modelRole = com.hopa.contracts.telemetry.ModelRole.PRIMARY_SCORER,
                )
            }.onFailure {
                android.util.Log.w("HopaTree", "ranker failed to open", it)
            }.getOrNull()?.also { treeScorerCache = it }
        }
    }

    override val ramGb: Int
        get() = run {
            val manager = context.getSystemService(Context.ACTIVITY_SERVICE) as android.app.ActivityManager
            val info = android.app.ActivityManager.MemoryInfo()
            manager.getMemoryInfo(info)
            (info.totalMem / 1_073_741_824L).toInt()
        }

    override val freeBytes: Long
        get() = context.filesDir.usableSpace

    override val settings: SettingsRepository = DataStoreSettingsRepository(
        context = context,
        secrets = KeystoreSecretStore(context),
    )

    /** The catalogue id of the model that answers on-device turns; empty = newest. */
    @Volatile
    private var selectedModel: String = ""

    init {
        com.hopa.privacy.TurnLog.attach(
            com.hopa.privacy.TurnLogFile(context),
        )
        // Follow the picked model so the engine's file and the receipt's name
        // can never disagree, without blocking the first turn on DataStore.
        kotlinx.coroutines.CoroutineScope(
            kotlinx.coroutines.SupervisorJob() + kotlinx.coroutines.Dispatchers.Default,
        ).launch {
            settings.settings.collect { current -> selectedModel = current.activeModelId }
        }
    }

    private val database = HopaDatabase.build(context)
    private val chatRows: ConversationStore = DbConversationStore(database)

    /**
     * Local writes notify the backend sync so a turn, rename or delete reaches
     * the PC promptly. Remote merges land through [ConversationStore.adopt],
     * which does not notify, so applying an op cannot trigger another push.
     */
    override val conversations: ConversationStore = SyncedConversationStore(
        inner = chatRows,
        onTurn = { sync.onLocalTurn(it) },
        onRename = { sync.onLocalRename(it) },
        onDelete = { sync.onLocalDelete(it) },
    )

    /** The backend engine; each pass builds its client from the stored identity. */
    private val sync: BackendSync by lazy {
        BackendSync(
            settings = settings,
            store = conversations,
            http = com.hopa.backend.sync.client.OkHttpSyncHttp(),
            scope = appScope,
        )
    }

    /** Thread ids a backend pass changed, or `""` for all of them. */
    override val conversationChanges: Flow<String>
        get() = sync.changes

    /**
     * The tables this client uses. A stored bundle wins over the bundled
     * snapshot; the file store falls back to it on any problem. `knowledge` is a
     * getter, so a bundle accepted between turns applies on the next one.
     */
    private val bundledKnowledge = com.hopa.data.catalog.AssetCatalogSource(context)
    val knowledgeStore: com.hopa.catalog.store.FileCatalogStore =
        com.hopa.catalog.store.FileCatalogStore(
            directory = java.io.File(context.filesDir, "knowledge"),
            fallback = bundledKnowledge.current(),
        )
    val knowledgeSource: com.hopa.catalog.store.CatalogSource = knowledgeStore
    override val knowledge: com.hopa.catalog.store.CatalogSnapshot get() = knowledgeSource.current()
    override val selectedConversation = MutableStateFlow<String?>(null)
    override val runGate = com.hopa.runtime.RunGate()
    /** The last wireless-pairing answer, shown on the Act page. */
    override val pairingStatus = MutableStateFlow<String?>(null)
    /**
     * Goals handed to the chat from outside (a deep link, a profile home).
     * A queue, not a slot: two links in a row must both run, and the second
     * must reach the parallel runner while the first holds the main turn.
     */
    override val pendingGoals = kotlinx.coroutines.channels.Channel<String>(
        kotlinx.coroutines.channels.Channel.UNLIMITED,
    )
    /** A file shared into the app, waiting in the composer. */
    override val pendingAttachment = MutableStateFlow<com.hopa.contracts.chat.Attachment?>(null)
    override val pendingNotice = MutableStateFlow<String?>(null)
    /** The last answer an app sent to `hopa://callback`; shown, not acted on. */
    val linkCallbacks = com.hopa.app.link.callback.LinkCallbackStore()
    /** Work that must outlive an Activity, such as a one-shot launch pairing. */
    val appScope = kotlinx.coroutines.CoroutineScope(
        kotlinx.coroutines.SupervisorJob() + kotlinx.coroutines.Dispatchers.IO,
    )
    /** The last launch-pairing outcome, shown on the Backend card. */
    override val backendNotice = MutableStateFlow<String?>(null)
    val intake = com.hopa.share.AttachmentIntake(context)
    override val packages = AndroidPackageCatalog(context)

    /** Typed actions on this phone: the system catalogue first, the helper second. */
    override val appFunctions: com.hopa.capabilities.apps.AppFunctionCatalog by lazy {
        com.hopa.capabilities.apps.SystemAppFunctionCatalog(context, shell)
    }
    override val recorder = DbRunRecorder(database.runRecordDao())
    override val runHistory = com.hopa.data.store.DbRunHistory(database.runHistoryDao())
    val pendingApprovals = com.hopa.data.store.DbPendingApprovalStore(
        database.pendingApprovalDao(),
    )
    override val memory = com.hopa.data.store.DbMemoryStore(database.memoryDao())
    override val skills = com.hopa.data.store.DbSkillStore(database.skillDao())

    /** Per-task app choices; written after a run, visible on the Apps screen. */
    override val usage: com.hopa.stores.UsageMemoryStore by lazy {
        com.hopa.data.store.DataStoreUsageMemory(context)
    }
    val clock = AndroidClock()

    /**
     * Which layer decides, and whether the others vote. Both are replaced as a
     * whole before a turn starts, so no step sees half of a new setting.
     */
    @Volatile
    private var decisionMode: DecisionMode = DecisionMode.Off

    @Volatile
    private var shadowDecisions = false

    /** Use these decision settings for the steps of the turns that start now. */
    override fun useDecisions(mode: String, shadow: Boolean) {
        decisionMode = DecisionMode.parse(mode)
        shadowDecisions = shadow
    }

    override fun stopTurn() {
        runCatching { runGate.cancel() }
        runCatching { localEngine.cancel() }
    }

    override suspend fun onDeviceModelName(): String {
        val file = localModelFile() ?: return "on-device"
        val id = file.name.substringBeforeLast('-', "")
        val name = com.hopa.inference.local.LocalModelCatalogue.models
            .firstOrNull { it.id == id }
            ?.name
            ?: id.ifBlank { "on-device" }
        val version = file.name
            .substringAfterLast('-', "")
            .removeSuffix(".gguf")
        return if (version.isBlank()) name else "$name ($version)"
    }

    /** The model directory: one file per catalogue id, named `<id>-<hash>.gguf`. */
    private fun modelDir(): java.io.File = java.io.File(context.filesDir, "models")

    /**
     * The file that answers an on-device turn.
     *
     * The picked id wins; without one (a fresh install) the newest file does, so
     * the engine and the receipt always name the same file.
     */
    private fun localModelFile(): java.io.File? {
        val files = modelDir().listFiles()
            ?.filter { it.isFile && it.name.endsWith(".gguf") }
            .orEmpty()
        if (selectedModel.isNotBlank()) {
            files.firstOrNull { it.name.startsWith("${selectedModel}-") }?.let { return it }
        }
        return files.maxByOrNull { it.lastModified() }
    }

    private val decisionVotes: DbDecisionVoteSink by lazy {
        DbDecisionVoteSink(database.decisionVoteDao(), clock) { decisionMode }
    }

    /** The layers this build ships; a new adapter is one entry here. */
    private val decisionRegistry: DecisionRegistry =
        DecisionRegistry(listOf(RulesDecisionLayer(), LaixDecisionLayer()))

    /**
     * A layer applies only to reading the screen. A change keeps the model and
     * the approval policy; a payment keeps the gate no matter what is selected.
     */
    val decisions: DecisionRuntime by lazy {
        DecisionRuntime(
            coordinator = DecisionCoordinator(decisionRegistry),
            mode = { decisionMode },
            shadow = { shadowDecisions },
            sink = decisionVotes,
            applies = { actionClass ->
                actionClass == ActionClass.READ && decisionMode !is DecisionMode.Off
            },
        )
    }

    /** Canonical commands that need no model at all. */
    val commands: IntentClassifier = IntentClassifier()

    /** Hand-written graphs for a few known apps; a miss goes to the model. */
    val graphs: GraphStepSource = HandGraphSource(GraphCatalog.load())

    override val decisionLayers: List<LayerMetadata>
        get() = decisionRegistry.all().map { it.metadata }

    override val graphPaths: List<String>
        get() = GraphCatalog.summary()

    override fun graphTarget(goal: String): com.hopa.decision.graph.GraphTarget? = graphs.target(goal)

    override fun activeDecision(actionClass: ActionClass): String =
        DecisionSelector(decisionRegistry).select(decisionMode, actionClass).layer?.metadata?.id
            ?: "model"
    /**
     * The gate settings, replaced as a whole when they change. The executor
     * reads one snapshot per step, so a turn that starts while Settings is being
     * saved cannot see half of the new list.
     */
    @Volatile
    private var gatePolicy = ApprovalPolicy()

    /** Use these settings for the turns that start now. */
    override fun useGate(trustedApps: Collection<String>, autonomous: Boolean) {
        gatePolicy = ApprovalPolicy(autonomous = autonomous, trustedApps = trustedApps)
    }

    val approval = UiApprovalGateway(pendingApprovals)
    val factory = RunRecordFactory(clock)
    val device = AccessibilityDevice(context) { settings.settings.first().ocr }

    /**
     * The off-screen browser behind `web.*` actions. One per process: a page
     * opened in one turn can be read in the next, and a redirect is visible.
     */
    val browser: com.hopa.contracts.ports.BrowserPort by lazy {
        com.hopa.capabilities.browser.AndroidBrowser(context)
    }
    override val voice = com.hopa.capabilities.voice.VoiceRecorder(context)
    val speaker = com.hopa.capabilities.voice.Speaker(context)
    /** Goals that run at the same time, each on its own hidden display. */
    val runner by lazy { com.hopa.app.runtime.ParallelRunner(this) }

    /** Why the last hidden-display start failed; empty when it worked. */
    override var lastBackgroundError: String = ""
        private set


    /**
     * The app's one gateway link. Pairing and the activity life cycle reach it
     * through here; [remoteRunner] is attached below as its delivery handler.
     */
    val backend: BackendSession by lazy {
        BackendSession(
            settings = settings,
            pairingFactory = { url -> com.hopa.backend.pairing.BackendPairing(url) },
            linkFactory = { credentials, name, version, pushToken, refresh ->
                com.hopa.backend.link.BackendClient(
                    credentials = { credentials },
                    pushToken = pushToken,
                    refresh = refresh,
                    deviceName = name,
                    appVersion = version,
                )
            },
            deviceName = Build.MODEL,
            appVersion = BuildConfig.VERSION_NAME,
            // Without google-services.json Firebase is never initialized, so
            // there is nothing to ask and no token to wait for.
            pushTokenFetch = {
                FirebaseApp.getApps(context).isNotEmpty() && PushTokenFetch.load()
            },
        )
    }

    /** The surface stack for the person's screenPath setting, shared by chat and remote runs. */
    override val surfaces: suspend (AppSettings) -> ScreenSourceDevice = { Surfaces.resolve(this, it) }

    /** Task ids the gateway delivered, so a redelivery inside a day is skipped. */
    private val processedTasks by lazy { ProcessedTaskStore.open(context) }

    /**
     * The group content key, decoded from the secret store. A sealed task
     * and a sealed reply both open with it; anything that is not 32 bytes means
     * the key is unusable, not a crash.
     */
    private suspend fun groupContentKey(): ByteArray? =
        runCatching { java.util.Base64.getDecoder().decode(settings.backendContentKey()) }
            .getOrNull()
            ?.takeIf { it.size == 32 }

    /** The group's devices for the send composers; shared with the sidecar's call. */
    val deviceList = com.hopa.backend.devices.DeviceListClient()

    /** One OkHttp pool for every file download, shared across receives. */
    private val fileHttpClient = OkHttpClient()

    /**
     * A task this phone sends to a peer: seal the goal, send it, then show the
     * peer's sealed answer. One composer, one in-flight send.
     */
    val sentTasks by lazy {
        com.hopa.app.link.remote.RemoteTaskSender(
            deviceId = { backend.deviceId },
            link = { backend.currentLink() },
            contentKey = { groupContentKey() },
        )
    }

    /**
     * A task delivered by the gateway runs on the configured surface and answers
     * on the wake socket. One at a time, so two deliveries never fight over the
     * screen.
     */
    val remoteRunner by lazy {
        RemoteTaskRunner(
            deviceId = { backend.deviceId },
            link = { backend.currentLink() },
            processed = processedTasks,
            settings = { settings.settings.first() },
            // The group key opening a sealed delivery; a blank or malformed
            // stored key means a sealed task cannot open and is refused.
            contentKey = { groupContentKey() },
            surfaces = { current -> surfaces(current) },
            screen = { current -> Surfaces.state(this, current) },
            runGate = runGate,
            foreground = { AppVisibility.foreground },
            startService = { startRunServiceInternal() },
            stopService = { stopRunServiceInternal() },
            postApproval = { Notifier.postApproval(context) },
            releaseSurface = { Surfaces.release() },
            run = { request: RemoteRunRequest -> RemoteRuns.execute(this, request) },
            receiveFile = { file: com.hopa.backend.link.FileFields ->
                // The gateway URL and access token follow the live pairing, so a
                // re-pair keeps downloading; the OkHttp pool is shared.
                val current = settings.settings.first()
                val http = com.hopa.backend.files.client.OkHttpFileHttp(
                    baseUrl = com.hopa.backend.pairing.BackendUrls.httpBase(current.backendUrl),
                    token = { settings.backendAccessToken() },
                    client = fileHttpClient,
                )
                RemoteFileReceiver(
                    files = http,
                    contentKey = { groupContentKey() },
                    directory = { java.io.File(context.filesDir, "received") },
                    offer = { saved, name -> ReceivedFileOffer.offer(context, saved, name) },
                ).receive(file)
            },
            taskStarted = { backend.taskStarted() },
            taskFinished = { backend.taskFinished() },
        )
    }

    /**
     * P4: a PC action can ask this phone to approve it. The same sheet as a
     * local run is used, and the answer travels back on the gateway socket.
     */
    val remoteApproval by lazy {
        com.hopa.app.link.remote.RemoteApprovalRunner(
            deviceId = { backend.deviceId },
            link = { backend.currentLink() },
            ask = approval::ask,
            sign = approvalSigner::sign,
            foreground = { AppVisibility.foreground },
            postApproval = { Notifier.postApproval(context) },
            taskStarted = { backend.taskStarted() },
            taskFinished = { backend.taskFinished() },
        )
    }

    init {
        // A delivered task runs on the surface the person configured. An
        // approval request is different: it only shows the question and sends
        // the answer back, so it must not claim the screen or run a turn.
        backend.onTask = { task -> remoteRunner.handle(task) }
        backend.onApproval = { task -> remoteApproval.handle(task) }
        // A diagnostic is plaintext and not goal-bearing; the session acks it
        // regardless. Nothing here reads or logs the body (trace/id only).
        backend.onDiagnostic = { }
        // A peer's write is a hint to pull; the pass itself decides what is new.
        backend.onSyncChanged = { sync.onRemoteChanged() }
        // The answer to a task this phone sent; a composer shows it, nothing runs.
        backend.onReply = { frame -> sentTasks.onReply(frame) }
        // A refused create: the composer matches it by the send's trace.
        backend.onError = { frame -> sentTasks.onError(frame) }
        // Local writes are only pushed while a group identity is stored;
        // signed out, a debounced trigger would only read settings and stop.
        appScope.launch {
            settings.settings.collect { current ->
                if (current.backendDeviceId.isNotBlank()) sync.start() else sync.stop()
            }
        }
        // A reconnect while the app stays in the foreground must pull too: the
        // socket replays nothing a peer wrote while it was down and v0 has no
        // push wake for sync. Only entering `Live` counts, not a re-emit.
        val liveSync = LiveSyncTrigger { sync.onLinkLive() }
        appScope.launch {
            backend.state.collect { liveSync.onState(it) }
        }
    }

    private fun startRunServiceInternal() {
        RunService.start(context)
    }

    private fun stopRunServiceInternal() {
        RunService.stop(context)
    }

    /** The hidden background display: one helper process, one loopback port. */
    val displayToken = com.hopa.capabilities.display.client.DisplayToken(context)
    override val shell = com.hopa.capabilities.display.client.ShellClient(displayToken.value)

    /**
     * Wireless debugging inside the app: pair once with the code Android shows,
     * then adbd gives this app shell and no PC is needed.
     */
    val wireless = com.hopa.capabilities.display.client.WirelessShell(context)

    /**
     * A device on the background display, or null when no helper can be reached.
     * The supervisor starts one when nothing answers and reports why when it
     * cannot, so a turn never drives a socket that only looks connected.
     */
    override suspend fun backgroundDevice(): DevicePort? =
        kotlinx.coroutines.withContext(kotlinx.coroutines.Dispatchers.IO) {
            val status = helper.ensure()
            if (status !is com.hopa.capabilities.display.client.HelperStatus.Running) {
                lastBackgroundError = (status as? com.hopa.capabilities.display.client.HelperStatus.Failed)
                    ?.reason
                    .orEmpty()
                    .ifBlank { "the hidden screen is not running" }
                return@withContext null
            }
            val metrics = context.resources.displayMetrics
            val device = com.hopa.capabilities.display.client.ShellDisplayDevice(shell, context)
            if (device.start(metrics.widthPixels, metrics.heightPixels, metrics.densityDpi)) {
                lastBackgroundError = ""
                device
            } else {
                lastBackgroundError = device.error.ifBlank { "the helper refused a display" }
                null
            }
        }

    /**
     * A device for typed calls when the helper already answers. It starts no
     * display: app functions go through the shell socket, so a run on the
     * visible screen can call them without opening a hidden screen.
     */
    suspend fun typedCallsDevice(): DevicePort? =
        kotlinx.coroutines.withContext(kotlinx.coroutines.Dispatchers.IO) {
            val answers = runCatching { shell.connect() }.getOrDefault(false)
            if (!answers) {
                null
            } else {
                com.hopa.capabilities.display.client.ShellDisplayDevice(shell, context)
            }
        }

    /**
     * One owner for the helper's life. `connect` heals a stale socket on its own
     * (it pings first), and `start` asks adbd, then the paired PC.
     */
    override val helper = com.hopa.capabilities.display.client.HelperSupervisor(
        ping = { shell.connect() },
        start = { startHelperOnPhone() },
        stop = { shell.close() },
        pause = { kotlinx.coroutines.delay(it) },
    )
    override val helperStatus = helper.status

    /** Ask the phone's own adbd first; fall back to the paired PC. */
    private suspend fun startHelperOnPhone(): Boolean {
        val startedHere = runCatching { wireless.connectAndStartHelper(displayToken.value) }
            .getOrDefault("")
            .contains("ready")
        return startedHere || startHelperThroughBridge()
    }

    /** Pair with this phone's own adbd, then start the helper with that shell. */
    override suspend fun pairWireless(address: String, code: String): String =
        kotlinx.coroutines.withContext(kotlinx.coroutines.Dispatchers.IO) {
            val host = address.substringBefore(':').trim()
            val port = address.substringAfter(':', "").trim().toIntOrNull()
            if (host.isEmpty() || port == null) {
                return@withContext "Use the address Android shows: ip:port"
            }
            val paired = wireless.pair(host, port, code)
            if (!paired.startsWith("Paired")) {
                return@withContext paired
            }
            val started = wireless.connectAndStartHelper(displayToken.value)
            if (started.contains("ready") && shell.connect()) {
                "Wireless shell is ready; the hidden screen can be used"
            } else {
                started
            }
        }

    /** Ask the paired PC to start the helper on the phone as shell. */
    private suspend fun startHelperThroughBridge(): Boolean {
        val current = settings.settings.first()
        if (current.bridgeUrl.isBlank()) {
            return false
        }
        val token = settings.bridgeToken()
        if (token.isBlank()) {
            return false
        }
        return runCatching {
            com.hopa.bridge.session.BridgeClient(current.bridgeUrl, token)
                .startHelper(token = displayToken.value)
            true
        }.getOrDefault(false)
    }

    /**
     * One engine for the process: the file is resolved per turn, so importing or
     * deleting a model takes effect without a restart.
     */
    private val localEngine: com.hopa.engine.llama.LlamaEngine = com.hopa.engine.llama.LlamaEngine(
        pathProvider = { localModelFile()?.absolutePath },
        thermalStatus = {
            (context.getSystemService(Context.POWER_SERVICE) as android.os.PowerManager)
                .currentThermalStatus
        },
    )

    private val maiUiEngine: com.hopa.engine.llama.MaiUiMtmdEngine =
        com.hopa.engine.llama.MaiUiMtmdEngine(
            configProvider = { maiUiConfig() },
            thermalStatus = {
                (context.getSystemService(Context.POWER_SERVICE) as android.os.PowerManager)
                    .currentThermalStatus
            },
        )

    val maiUiPreprocessor: com.hopa.agent.decision.vlm.MaiUiImagePreprocessor =
        com.hopa.engine.llama.AndroidImagePreprocessor()

    /** Free the model's memory when Android is short or the app is in the background. */
    fun releaseLocalModel() {
        localEngine.release()
        maiUiEngine.release()
    }

    suspend fun preloadMaiUiIfConfigured() {
        maiUiEngine.preloadIfConfigured()
    }

    override val modelFactory: ModelFactory = ModelFactory(localEngine = localEngine)

    override val localTokens: kotlinx.coroutines.flow.Flow<String> = localEngine.tokens

    private val rawModel = SettingsModelPort(settings, modelFactory, ProviderChoiceRules())
    private val rawCloudModel: ModelPort = CloudModelPort(settings, modelFactory)

    val model: ModelPort by lazy {
        com.hopa.runlog.telemetry.TimedModelPort(
            delegate = rawModel,
            timer = modelCallTimer,
            modelNameProvider = {
                if (selectedModel.isNotBlank()) selectedModel else "hopa-primary-llm"
            },
            modelRole = com.hopa.contracts.telemetry.ModelRole.LOCAL_LLM,
            quantizationProvider = { "Q4_K_M" },
        )
    }

    /** The last rung: the API model, used only when the turn allows it. */
    val cloudModel: ModelPort by lazy {
        com.hopa.runlog.telemetry.TimedModelPort(
            delegate = rawCloudModel,
            timer = modelCallTimer,
            modelNameProvider = { "cloud-api" },
            modelRole = com.hopa.contracts.telemetry.ModelRole.CLOUD_LLM,
            quantizationProvider = { "fp16/cloud" },
        )
    }

    val maiUiFallbackModel: ModelPort by lazy {
        com.hopa.runlog.telemetry.TimedModelPort(
            delegate = maiUiEngine,
            timer = modelCallTimer,
            modelNameProvider = { maiUiConfig().modelName },
            modelRole = com.hopa.contracts.telemetry.ModelRole.FALLBACK_VLM,
            quantizationProvider = { maiUiConfig().quantization },
        )
    }
    /** Shared by the settings screen's "Test the model" button. */

    /** A bridge-backed device when Settings has an address and a token. */
    suspend fun bridgedDevice(): DevicePort? {
        val current = settings.settings.first()
        if (!current.useBridge || current.bridgeUrl.isBlank()) {
            return null
        }
        val token = settings.bridgeToken()
        if (token.isBlank()) {
            return null
        }
        val client = com.hopa.bridge.session.BridgeClient(
            baseUrl = current.bridgeUrl,
            token = token,
            refresh = {
                val saved = settings.bridgeRefresh()
                if (saved.isBlank()) {
                    null
                } else {
                    runCatching {
                        com.hopa.bridge.session.BridgeClient(
                            current.bridgeUrl,
                            "",
                        ).refreshSession(saved)
                    }.getOrNull()?.let { session ->
                        settings.setBridgeToken(session.token)
                        settings.setBridgeRefresh(session.refresh)
                        session.token
                    }
                }
            },
        )
        return com.hopa.bridge.device.AdbDevice(client, clock)
    }

    /**
     * Bring the chat back after a run that happened in another app. Android may
     * refuse a background activity start; the caller posts a notification too, so
     * a refusal still leaves a way in.
     */
    override fun bringToFront() {
        val intent = android.content.Intent(context, com.hopa.app.MainActivity::class.java)
            .addFlags(
                android.content.Intent.FLAG_ACTIVITY_NEW_TASK or
                    android.content.Intent.FLAG_ACTIVITY_SINGLE_TOP or
                    android.content.Intent.FLAG_ACTIVITY_REORDER_TO_FRONT,
            )
        runCatching { context.startActivity(intent) }
    }

    /** Read a reply aloud: the PC voice when a bridge is configured, else TTS. */
    override suspend fun speak(text: String): Boolean {
        val current = settings.settings.first()
        val token = settings.bridgeToken()
        if (current.bridgeUrl.isNotBlank() && token.isNotBlank()) {
            val wav = runCatching {
                com.hopa.bridge.session.BridgeClient(current.bridgeUrl, token).speak(text)
            }.getOrNull()
            if (wav != null) {
                return speaker.play(wav)
            }
        }
        return speaker.speak(text)
    }

    /** Speech to text through the PC bridge; null when no bridge is configured. */
    override suspend fun transcribe(wav: ByteArray): String? {
        val current = settings.settings.first()
        if (current.bridgeUrl.isBlank()) {
            return null
        }
        val token = settings.bridgeToken()
        if (token.isBlank()) {
            return null
        }
        return com.hopa.bridge.session.BridgeClient(current.bridgeUrl, token)
            .transcribe(wav)
    }

    /** The conversation half of the bridge, when one is configured. */
    private suspend fun chatSync(): com.hopa.app.link.sync.ChatSync? {
        val current = settings.settings.first()
        if (!current.useBridge || current.bridgeUrl.isBlank()) {
            return null
        }
        val token = settings.bridgeToken()
        if (token.isBlank()) {
            return null
        }
        return com.hopa.app.link.sync.ChatSync(
            conversations = conversations,
            transport = com.hopa.bridge.chat.BridgeChatTransport(
                com.hopa.bridge.session.BridgeClient(current.bridgeUrl, token),
            ),
        )
    }

    override suspend fun syncChats(): ChatSyncOutcome? {
        // One owner: with backend credentials the op log merges and the bridge
        // is never built; the bridge must not run beside it or two writers
        // would fight over the same tombstones.
        val engine = backendSync()
        if (engine != null) {
            return when (val outcome = engine.syncNow()) {
                is SyncOutcome.Done -> ChatSyncOutcome(
                    adopted = outcome.applied,
                    tombstoned = 0,
                    skipped = outcome.skippedTurns,
                    skippedRemote = outcome.skippedRemote,
                )
                SyncOutcome.SignedOut -> null
                is SyncOutcome.Failed -> throw IllegalStateException(outcome.code)
            }
        }
        val bridge = chatSync() ?: return null
        val report = bridge.run()
        return ChatSyncOutcome(adopted = report.adopted, tombstoned = report.tombstoned)
    }

    /**
     * The backend engine when it owns merge: a pairing plus a group key.
     * The check reads the secret store, so it is suspend.
     */
    internal suspend fun backendSync(): BackendSync? =
        if (SyncOwnership.owner(settings) == SyncOwner.BACKEND) sync else null

    /**
     * True while the backend op log owns chat merge: a local undo or restore
     * could not reach the other devices, so the screens refuse that action.
     */
    override suspend fun backendOwnsChats(): Boolean =
        SyncOwnership.owner(settings) == SyncOwner.BACKEND

    /** One pass off the main thread, e.g. when the app comes to the front. */
    fun requestSync() {
        appScope.launch { sync.syncNow() }
    }

    override val backendState: StateFlow<com.hopa.backend.link.BackendState>
        get() = backend.state

    override val backendTask: StateFlow<com.hopa.backend.link.BackendTaskState>
        get() = backend.task

    override suspend fun connectShell(): Boolean =
        runCatching { shell.connect() }.getOrDefault(false)

    override fun notificationsAllowed(): Boolean = Notifier.permissionGranted(context)

    override fun postTestNotification(): Boolean = Notifier.postTest(context)

    override suspend fun pairGateway(link: com.hopa.backend.pairing.PairingLink): String =
        backend.pair(link).fold(
            onSuccess = { "Gateway paired; this phone can receive tasks" },
            onFailure = { error ->
                "Gateway: ${error.message ?: error::class.simpleName}"
            },
        )

    override suspend fun disconnectGateway(): String {
        runCatching { backend.disconnect() }
        return "Disconnected; the pairing is kept"
    }

    override fun backendToken(): String? = FirebaseToken.current()

    override fun fcmAvailable(): Boolean = FirebaseApp.getApps(context).isNotEmpty()

    override fun backendName(): String = BackendLaunchName.value

    /** Signs this phone's approval answers (ADR-0032); the key is created on first use. */
    val approvalSigner by lazy { com.hopa.app.link.remote.ApprovalSigner(settings) }

    override suspend fun approvalKeyFingerprint(): String = approvalSigner.fingerprint()

    override fun pairWirelessFromScreen() {
        PairingService.start(context, PairingService.MODE_AUTO)
    }

    override fun pairWirelessWaiting() {
        PairingService.start(context, PairingService.MODE_WAIT)
    }

    override fun requestScreenCapture() {
        ScreenCaptureRequester.request()
    }

    override fun stopScreenCapture() {
        ScreenCaptureService.stop(context)
    }

    override val pendingApproval: StateFlow<com.hopa.contracts.approval.ApprovalRequest?>
        get() = approval.pending

    override val tasks: StateFlow<List<com.hopa.contracts.task.TaskItem>>
        get() = runner.tasks

    override fun resolveApproval(allow: Boolean) {
        approval.resolve(allow)
    }

    override fun canStartTask(): Boolean = runner.canStart()

    override fun startTask(goal: String) {
        runner.start(goal)
    }

    override fun dismissTask(id: String) {
        runner.dismiss(id)
    }

    override suspend fun deleteAttachment(attachment: com.hopa.contracts.chat.Attachment) {
        intake.delete(attachment)
    }

    override fun planRequest(
        goal: String,
        runId: String,
        traceId: String,
    ): com.hopa.agent.turn.TurnRequest = runs.planRequest(goal, runId, traceId)

    override suspend fun request(
        goal: String,
        device: com.hopa.observation.source.ScreenSourceDevice,
        settings: com.hopa.stores.AppSettings,
        runId: String,
        traceId: String,
        history: List<com.hopa.contracts.model.ModelMessage>,
        onProgress: ((String) -> Unit)?,
        appPlan: com.hopa.agent.plan.AppPlan?,
    ): com.hopa.agent.turn.TurnRequest =
        runs.request(
            goal = goal,
            device = device,
            settings = settings,
            runId = runId,
            traceId = traceId,
            history = history,
            onProgress = onProgress,
            appPlan = appPlan,
        )

    override suspend fun runTurn(
        request: com.hopa.agent.turn.TurnRequest,
        isCancelled: () -> Boolean,
    ): com.hopa.agent.turn.TurnOutcome = runs.run(request, isCancelled)

    override fun releaseSurfaces() {
        Surfaces.release()
    }

    override fun isForeground(): Boolean = AppVisibility.foreground

    override fun postAnswer(text: String) {
        Notifier.postAnswer(context, text)
    }

    override fun startRunService() = startRunServiceInternal()

    override fun stopRunService() = stopRunServiceInternal()

    /**
     * The provider operations the model may name. Only a declared operation is
     * listed; the executor and the call client refuse anything else. A provider
     * with no operations is not offered, so the prompt does not advertise a call
     * that cannot run.
     */
    fun providerPrompt(): String {
        val declared = oauthProviders.all().filter { it.operations.isNotEmpty() }
        if (declared.isEmpty()) {
            return ""
        }
        val linked = linkedAccounts.list()
        val now = System.currentTimeMillis()
        val lines = declared.map { provider ->
            val account = linked.firstOrNull { it.provider.equals(provider.id, ignoreCase = true) }
            val state = if (account?.active(now) == true) "linked" else "not linked"
            val operations = provider.operations.joinToString("; ") { operation ->
                val flags = buildList {
                    add(operation.scope)
                    if (operation.write) add("write")
                    if (operation.payment) add("payment")
                }.joinToString(", ")
                val description = operation.description.takeIf { it.isNotBlank() }
                    ?.let { " - $it" }
                    .orEmpty()
                "${operation.id} ($flags)$description"
            }
            "${provider.id} [${provider.app}] ($state): $operations"
        }
        return "PROVIDER OPERATIONS (a 'not linked' provider needs linking in " +
            "Connected apps before a call):\n" + lines.joinToString("\n")
    }

    /** One executor per device path, sharing the gate snapshot, approval and recorder. */
    fun executorFor(device: DevicePort): ActionExecutor = ActionExecutor(
        device = device,
        browser = browser,
        system = AndroidSystemPort(context),
        sandbox = null,
        comparisons = comparisonPort,
        policy = { gatePolicy },
        approval = approval,
        recorder = recorder,
        factory = factory,
        clock = clock,
        providerCalls = providerCalls,
    )

    /** Recipes that were replayed before; a matching goal runs without the model. */
    override val recipes by lazy { com.hopa.agent.recipe.RecipeStore(java.io.File(context.filesDir, "recipes.txt")) }

    /** Where a turn stopped, so the person can be offered that screen later. */
    override val snapshots by lazy {
        com.hopa.agent.snapshot.SnapshotStore(java.io.File(context.filesDir, "snapshots.json"))
    }

    /** The one path from a goal to an answer: chat, parallel runs and deliveries. */
    val runs by lazy { com.hopa.app.runtime.RunCoordinator(this) }

    /** Asks the backend for a newer knowledge bundle; a failure keeps the copy. */
    val knowledgeUpdater by lazy {
        com.hopa.app.link.sync.CatalogUpdater(backend, knowledgeStore)
    }
}
