## Environment record (what the published live runs used)

Recorded from the machine that produced the results, 2026-12-09.

- Device: Android emulator (AVD), Android 13, API level 33, google_apis, x86_64
  (system-images/android-33/google_apis/x86_64). AVD per the AndroidWorld README
  (Pixel 6 profile, name AndroidWorldAvd), AndroidWorld apps installed.
  Live runs used a disposable copy of the AVD disk; the original was hashed before/after.
- Emulator launch: console port 5554 AND gRPC port 8554
  (`emulator -avd AndroidWorldAvd -port 5554 -grpc 8554 ...`).
  Without `-grpc 8554`, android_world's controller cannot connect
  (fails in android_env with "Failed to connect to the emulator").
- android_world: google-research/android_world @ 55ddaf5edc6f6c25673aed343907d5b9dca66f84 (2026-10-23).
  Its pyproject requires Python >= 3.11; our runs used CPython 3.12. Python 3.10 fails at import (typing.Self).
- JDK: Temurin OpenJDK 17.0.21.1+2 for the Gradle build and the awbridge binary (system Java 11 cannot run it).
- Gradle: use the upstream HOPA wrapper jar - this branch ships gradlew but not
  gradle/wrapper/gradle-wrapper.jar; copy it from an upstream HOPA checkout
  (apps/android/gradle/wrapper/gradle-wrapper.jar) into apps/awbridge/gradle/wrapper/,
  then `./gradlew :awbridge:installDist`. Wrapper resolves Gradle 9.6.0.
- Scorer: llama.cpp release b12534 PLUS droidflow_mmbert_packed_b12534.patch (see BUILD.md
  section "Required patch"); scorer_server built from scorer_server/scorer_server.cpp;
  GGUF c1_last_f32.gguf, sha256 c87096534709889f4a6a1a1bd206694dbd4160b7e4bffd3a1afd17bcfc53db6d;
  CPU, 4 threads (`scorer_server <model.gguf> 4`).
- Checkpoint behind the GGUF: model.safetensors sha256
  3a137e3394603b59a084dcfe00017fa4fd3e48565633dcf840bf994bbfb66a45 (same weights as the
  v2-repaired HF release). GGUF was made via ONNX export + an external ONNX-to-GGUF
  converter; llama.cpp's convert_hf_to_gguf.py was tried and rejected (missing metaspace
  prepend + pooling). Parity vs PyTorch: max abs diff 3.75e-05 over 200 validation steps.
- Run command (one task, emulator already booted):
  `HOPA_SKILLS_V1=1 python run_task.py --task SystemWifiTurnOff --binary <awbridge> --server <scorer_server> --gguf <model.gguf> --adb <adb> --seed <seed> --max-steps 15 --wall-s 600`
