---
name: simple_sms_messenger
platform: android
packages:
  - com.simplemobiletools.smsmessenger
app_names:
  - simple sms messenger
  - sms
keywords:
  - sms
  - text message
vlm_first: false
vlm_first_intents:
  - resend
  - forward
multi_item: false
suppress_early_commit: false
---

## Card
New/Send: thread or `+` (`Start a conversation`), enter recipient -> message -> Send/SMS. Resend: open target thread -> long-press last sent message -> `Copy` -> paste into input box & Send. Forwarded info: open sender thread to read address first -> Back -> open/start recipient thread -> type that address -> Send.

## Pitfalls
- Verify both the recipient number and the message body are placed in their distinct fields before tapping Send.
