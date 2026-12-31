# tinyasr

A copy of [dkaraush/tinyasr](https://github.com/dkaraush/tinyasr), a small speech recognition library in pure Rust, at
commit `c2e03f26442ab2e4b9e14c3919a85eede2f86d84` of 29 December 2026. Stream Player uses it to write Vietnamese subtitles.

What is different here:

- `src/plain.rs` is new, with one line for it in `src/lib.rs`: only the recognizer, for a program that finds speech and
  makes lines by itself. It gives each piece of text with its time and how sure the model is of it.
- The models, the web demo and the benchmarks are left out. The models are at
  [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR).

For everything else, see the original.

License: Apache 2.0, as the original, see [LICENSE](LICENSE).
