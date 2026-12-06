plugins {
    id("hopa.kotlin-jvm")
    alias(libs.plugins.kotlin.serialization)
    application
}

dependencies {
    implementation(project(":contracts"))
    implementation(project(":catalog"))
    implementation(project(":agent"))
    implementation(project(":runlog"))
    implementation(project(":decision"))
    implementation(libs.kotlinx.serialization.json)
    implementation(libs.kotlinx.coroutines.core)
    testImplementation(libs.junit)
    testImplementation(libs.kotlinx.coroutines.test)
}

application {
    mainClass.set("com.hopa.awbridge.MainKt")
}
