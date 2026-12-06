pluginManagement {
    includeBuild("../../build-logic")
    repositories {
        google()
        mavenCentral()
        gradlePluginPortal()
    }
}

dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        google()
        mavenCentral()
    }
    versionCatalogs {
        create("libs") {
            from(files("../android/gradle/libs.versions.toml"))
        }
    }
}

rootProject.name = "hopa-awbridge"

// Only the pure-JVM core the AgentLoop needs. No Android modules.
for (m in listOf("contracts", "catalog", "observation", "runlog", "runtime", "agent", "decision")) {
    include(":$m")
    project(":$m").projectDir = file("../../core/$m")
}
include(":awbridge")
project(":awbridge").projectDir = file("app")
