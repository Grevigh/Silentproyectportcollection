# Native Vulkan on Mali-G57: missing world with working map

Investigation: 2026-12-30. Xbox backend reviewed at `e0a3077`. Scope: SH2 Infinix X6882 capture and sessions 010/011, with SH4 and other phones as comparisons. No recording, private logs or game data are included here.

**First question:** does the first opaque world pass produce geometry? Check that before changing playback, presentation mode, shader precision or performance settings. A working map exercises an in-game 2D path and presentation; Android touch controls alone would be weaker evidence. A game can keep mixing audio, responding to input and submitting draws without ever producing a visible world.

## Follow-up: itel S666LN (MT6789, Arm 08001000)

The 08:28:35 SH2 build sampled a flat intermediate (70–70) and output (72–72) at frames 1459 and 1579 after varied movie samples. SH4 (08:30:54) opened `m_00.xmv` at 20.226 s. Frames 1201 and 1501 had black grids with `video=00`. Those grids alone cannot distinguish a fade from a missing image. The guest creates linear format 0x12 textures around 0x12A77 and 0x12A88. The movie player takes the pair at 0x1F69B, decodes to the texture at player+0x3C and publishes it at +0x38 (0x1F8B2). The old packed-video test missed both.

[Black-Android (MIT)](https://github.com/RanggaCasper/Black-Android/blob/ce1371d95a3482382e33e65460b2c1ce8f448676/native/vk_shader.cpp#L48-L53) and [ShaolinMonks-Android (MIT)](https://github.com/RanggaCasper/ShaolinMonks-Android/blob/2e346bcad9109b795b126ebcc558f036eeb35344/native/vk_shader.cpp) discuss glslang's unoptimized opaque arguments. Four local modules contained Function pointers to images/samplers even though the installed validator passed them. The Xbox generator now emits per-stage descriptor references directly. [CGT-XBERecomp (GPL-3.0)](https://github.com/potatorecomp/CGT-XBERecomp/blob/9b8d0642d82cb98ca6df2307dc7747f65f22dd4e/android/native/vulkan.cpp#L4912-L4925) describes widened three-component vertex fetches. Here the SDK converts the stream if the host fetch goes beyond the stride.

Local llvmpipe checks covered SH2 and SH4 on simulated legacy Mali, generic 1.1, 1.2 and 1.3. A 10-instruction SH2 and 12-instruction SH4 guest vertex program with synthetic inputs exercised varying W, fog, two streams, culling, depth rejection and a programmable combiner; a variant added relative indexing. The largest channel difference against raw GPU input was 1/255 on SH2 and 0 on SH4. Alternating synthetic BGRA frames displaced stale targets. Both new 28-module test sets passed Vulkan 1.1 validation and had no opaque Function pointers. These are not phone captures. See [current selection and probe fields](VULKAN_COMPATIBILITY.md#xbox-world-and-movie-compatibility).

[CI 52711419167](https://github.com/luhaouyu/SilentHillCollection-Android/actions/runs/52711419167) merged both profiles from `f002590` (SH2 3.8M, SH4 2.9M) and selected `USE`. CMake suppresses stale/unprofiled diagnostics; the log cannot prove a match for every function. The next dev test uses `off`. With concurrent renderer changes this is not an isolated PGO comparison.

## What was measured

The 15.09 s recording contains 251 video frames with variable presentation times. For every decoded frame, crop a central 384×300 region at (448,100) in the 1280×562 image, downsample to 96×75 and inspect 8-bit grayscale. This avoids the touch controls and FPS counter. Inspect the full picture separately to identify the map. Timestamps are the first and last **sampled** frames of each run.

| Video time | Frames | Observation |
| --- | ---: | --- |
| 0.000–4.121 s | 68 | Entire measured patch zero. Controls still respond. |
| 4.173–9.622 s | 91 | Map fades in, pans and zooms; measured peak 167. |
| 9.671–15.005 s | 92 | Patch returns to zero. Movement/run input remains visible. |

The audio track has signal in every complete one-second interval (approx. −30 to −19 dBFS RMS). The recording shows sustained missing gameplay around a working map. Its average capture rate of 16.64 fps cannot exclude faster flicker on the panel. The recording has no shared frame marker with the logs; do not equate their timestamps.

- **010**: `compat=mali-g57-vk11`, Vulkan 1.1.177, Arm `08001000`, D24S8, 100%, FXAA/filter off. Scene flags clear at 60.074 s; last RGB probe at 56.343 s. Map assets open at 74.939–76.025 s. At 73.589 / 77.606 / 81.623 s the performance windows report 173/10, 3/1, 236/10 draws/passes, respectively. Clean exit. There is **no RGB sample bracketing that map**. The earlier five all-zero grids out of ten scripted probes may include legitimate black fades.
- **011**: same device, settings and build timestamp. `toilet.sfd` opens at 17.532 s. Five YUY2 probes have decoded range 0–135 and varying target maxima (78, 61, 107, 109, 18) with nonzero chroma. Flags switch to `C0` at 37.965 s. At frame 1692 the first eligible intermediate grid is 70–70 and target 71–72 with zero chroma. This places one flat sample upstream of presentation. It is not a capture of every pass; fog, a fade or a mask can legitimately be flat. Surface loss at 43.717 s follows backgrounding at 43.702 s, after the flat sample.
- Both logs identify a Dec 30 08:28:35 build, consistent with the `e0a3077` CI window. They do not embed a commit hash. Do not attribute the clip to the older device-loss failures in 001–009.
- **Other devices**: X6827 ([G96][g96]) and S666LN ([G99][g99]) report the same Mali-G57 MC2 driver and 1.1.177. TECNO KN3 (UMS9230) reports Mali-G57, Arm `0C401000`, 1.3.278. These are r32p1 vs r49p1 version fields. Android supplies the [loader, while the vendor supplies the driver][android]. Different hardware, Android builds, driver revisions and selected rendering paths are confounded. This is not proof of a Helio-wide fault. No matching SH4 map capture was available.

## The diagnostic blind spot

In `engine/video/xbox/vk_backend.cpp`, `ProbeDue` on SH2 depends on video, the following 900 presents or scripted flags. `ProbeCutscene` advances by 120 presents. With continuous acquisition, `120 % 3 == 0` and `120 % 2 == 0`: each sample can hit the same frame slot and parity. For the 011 movie the frame numbers are 1092, 1212, 1332, 1452, 1572. SH4's 300-present periodic trigger has the same parity issue. A skipped acquire or changing eligibility can alter this pattern. Do not infer a swapchain index from slot number. `scene_min=-1` means no matched intermediate in that slot, not black. A mid-frame synchronous flush can also reset the intermediate sample.

**Next diagnostic experiment (proposal, not part of the tested APK):**

1. On the affected profile with verbose diagnostics, sample six consecutive presents at start of gameplay and in short bursts every 125 presents, including unflagged gameplay. Six covers both parities across the three slots. Use the actual acquired image index, not a modulo assumption. Include frame, submission, slot, image, guest RT/DS address and dimensions, video/scene flags, draw counts and the first depth-writing VS/PS identifiers. Record enough recent bursts for before/open/after map.
2. Compare the first large colour target at a natural pass boundary, final guest colour before UI, and the corresponding on-screen picture. Add spatial luminance range or variance separately from chroma: a flat red surface has a large RGB min/max spread. Use the existing per-slot readback after the normal fence. Mark missing stages explicitly. For a single-pass scene, use a frame debugger to inspect the draw before HUD rather than splitting every pass. Probe copies perturb tiling; repeat with probes off.
3. Prefer [AGI frame profiling][agi] on a supported development device with a debuggable build. Capture one absent-world frame and one visible map. Inspect vertex inputs, clip-space position, viewport/scissor, depth clear/test, culling, write masks, sampled images and the last full-screen draw. Use [Android validation layers][layers] separately. A replay or instrumented run may change timing.

| Observed divergence | First test, one variable per run |
| --- | --- |
| World clear survives opaque draws | Check transformed positions, non-finite W/Z, index range and depth comparison. Compare the identical draw with locally rebased indices. Inspect depth/stencil contents and `k.wmask` before touching fog. |
| Geometry exists, colour becomes flat later | Find the first destructive draw. Inspect texture coordinates, target aliasing, actual source view and combiner inputs. A fog factor or mask can erase detail even with correct geometry. |
| Guest target varied, presentation black | Compare gamma LUT and plain present shader, then acquire/present and Android lifecycle. Test FIFO vs MAILBOX on the same save. |
| Failure tracks slot, not scene | Inspect that slot's dynamic UBO offsets, upload buffer, descriptor generation and resource retirement after `WaitValue`. If tracking image index instead, inspect WSI ownership. |
| Decoded video already flat | Compare adjacent decoded frames and movie timestamps before suspecting Vulkan. This alone cannot account for an interactive map over missing gameplay. |

## Native implementation audit

- **Presentation.** [Khronos][wsi], [Granite][granite] and [Filament][filament] retain present resources by acquired image. `swap_done_[present_index_]` already follows that pattern; `f.acquire` belongs to the in-flight slot. Logs report 8/7 images on X6827, 8 on S666LN, 11 on X6882 and 5 on KN3 despite three recording slots. Do not reduce the present semaphore array to three. [Recreation][recreate] deserves a separate resume test: queue idle is not a portable presentation-completion fence. `VK_EXT_swapchain_maintenance1` is conditional. [FIFO and MAILBOX][present] change pacing, not scene content.
- **Render targets.** [Khronos examples][sync] distinguish colour-to-sample, sample-to-attachment and same-layout depth reuse. [Godot][graph] groups resource transitions. Here `PrepareAttachments` handles reuse; `TransitionOn` handles uploads. `Feedback` snapshots a target before sampling it while attached. Check actual guest extents and the true last writer before adding barriers. [Synchronization validation][syncval] cannot rule out host races, aliasing, indirect index reads or wrong-but-valid bindings. `gpu_queue.cpp` snapshots headers and indices, not all guest texture bytes. `BlockOnResource` routes texture/surface locks through `Sync`; `ReadBack` can return early for addresses not in `written_`. Check producer/consumer order with a controlled test before imposing any extra wait.
- **Shader translation.** [ANGLE's scalar-to-vector OpSelect issue][angle] concerns SPIR-V 1.4. The local 21-module synthetic cache was SPIR-V 1.3, passed `spirv-val --target-env vulkan1.1` and had no such selection among 95 `OpSelect`s. These are not the phone's actual shaders. ANGLE's [dynamic stencil write mask][mask] case differs from our static write mask and dynamic reference. Its [dynamic rendering preference][dyn] also includes local read, and the affected phones use legacy passes. Avoid extrapolating those workarounds. Check the fixed-function alpha-kill and programmable clip paths in `xbox/shaders.cpp` for implicit LOD samples after divergent discards; [derivative uniformity matters][lod]. Verify generated SPIR-V for the failing draw first.
- **Indexed geometry experiment.** The older 007 trace includes negative base vertices. A local Vulkan test rendered indexed depth-tested 640×480 strips starting at 10, 14, 15, 16, 32768 and 65532 vs zero. Every pixel matched for SH2 and SH4 on llvmpipe with the simulated 1.1 Mali profile and 1.3 path (24 comparisons). This checks assembly and binding for a simple fixed-function draw, not proprietary drivers or translated game vertex programs.
- **Tile bandwidth.** [Arm's mobile samples moved to Khronos][arm]. Keep [known layouts][tiles], [targeted stage masks][barriers], [full clears and live attachments][loadstore], [cached descriptor sets][descriptors] and [fence-backed reads][idle]. A transfer-only clear can cost transaction elimination; keep it narrow. Never mark a target transient or discard it when a later pass, guest readback or present needs it. [Filament readback][readback] illustrates deferred completion. Avoid global idle per frame.

## Tools worth using

| Tool | Decision |
| --- | --- |
| [Arm libGPUCounters][hwc] / [G57 counter guide][g57] | Development profiling only where supported. Compare `MaliGPUActiveCy`, `MaliFragActiveCy`, `MaliFragEZSKillQd`, `MaliExtBusRdBy`, `MaliExtBusWrBy` across matched scenes. Normalize by frames and workload; a counter cannot prove what colour was drawn. |
| [SPIRV-Tools][spv] | Validate/disassemble offending cached modules offline. Inspect bindings, entry points, position, kills and derivatives. Do not infer correct image contents from successful validation. |
| [VMA][vma], [volk][volk] | Allocation/budget management and dispatch respectively. Consider after measuring allocation pressure or dispatch overhead. Neither replaces the vendor shader compiler. |
| [Swappy][swappy], [Perfetto FrameTimeline][perfetto] | Diagnose delivery/jank after image correctness. Check SurfaceView support. The guest already has tick and subtitle timing, so avoid adding a second limiter blindly. |

**Device test:** same save and settings, move for 5 s, open and pan the map for 5 s, close and move for 5 s. Keep the full session log, note visible changes and avoid backgrounding until the test ends. Compare a second run with the same save on a known-good phone. Separately verify the opening movie, subsequent scripted 3D and resume. A passing run must show moving scenery before and after the map, not just audio, FPS or a successful submit.

[wsi]: https://github.com/KhronosGroup/Vulkan-Guide/blob/b7f2c49895a90a52eecd81a0215ed576f7756232/chapters/swapchain_semaphore_reuse.adoc#L70-L112
[recreate]: https://github.com/KhronosGroup/Vulkan-Samples/blob/6a38c1d909a233a2a5ac26f57e6235d1733aa42c/samples/api/swapchain_recreation/README.adoc#L29-L91
[granite]: https://github.com/Themaister/Granite/blob/efc0d336c24ddeb344cf916e663d174a79d8e38c/vulkan/wsi.cpp#L1899-L1905
[filament]: https://github.com/google/filament/blob/4ba9a34739acd325f3fad13cbd5fde3ca8b33eac/filament/backend/src/vulkan/VulkanSwapChain.cpp#L247-L263
[sync]: https://github.com/KhronosGroup/Vulkan-Guide/blob/b7f2c49895a90a52eecd81a0215ed576f7756232/chapters/synchronization_examples.adoc#L518-L646
[graph]: https://github.com/godotengine/godot/blob/b729a56c899680fdc5093270d727c5c8f31479a9/servers/rendering/rendering_device_graph.cpp#L1458-L1488
[syncval]: https://github.com/KhronosGroup/Vulkan-ValidationLayers/blob/c34697386027f6882080c9b0dba061d9509abf55/docs/syncval_usage.md#L169-L176
[angle]: https://github.com/google/angle/blob/a2791a1034cd747bc0892921cba7343b09970452/src/libANGLE/renderer/vulkan/vk_renderer.cpp#L6611-L6627
[mask]: https://github.com/google/angle/blob/a2791a1034cd747bc0892921cba7343b09970452/src/libANGLE/renderer/vulkan/vk_renderer.cpp#L7207-L7211
[dyn]: https://github.com/google/angle/blob/a2791a1034cd747bc0892921cba7343b09970452/src/libANGLE/renderer/vulkan/vk_renderer.cpp#L7369-L7378
[lod]: https://github.com/KhronosGroup/Vulkan-Docs/blob/a90b847417076ab675abc2cbb582a930a6d5f770/chapters/shaders.adoc#L3896-L3911
[tiles]: https://github.com/KhronosGroup/Vulkan-Samples/blob/6a38c1d909a233a2a5ac26f57e6235d1733aa42c/samples/performance/layout_transitions/README.adoc#L51-L66
[barriers]: https://github.com/KhronosGroup/Vulkan-Samples/blob/6a38c1d909a233a2a5ac26f57e6235d1733aa42c/samples/performance/pipeline_barriers/README.adoc#L93-L122
[descriptors]: https://github.com/KhronosGroup/Vulkan-Samples/blob/6a38c1d909a233a2a5ac26f57e6235d1733aa42c/samples/performance/descriptor_management/README.adoc#L113-L139
[loadstore]: https://github.com/KhronosGroup/Vulkan-Samples/blob/6a38c1d909a233a2a5ac26f57e6235d1733aa42c/samples/performance/render_passes/README.adoc#L145-L153
[readback]: https://github.com/google/filament/blob/4ba9a34739acd325f3fad13cbd5fde3ca8b33eac/filament/backend/src/vulkan/VulkanReadPixels.cpp#L396-L410
[idle]: https://github.com/KhronosGroup/Vulkan-Samples/blob/6a38c1d909a233a2a5ac26f57e6235d1733aa42c/samples/performance/wait_idle/README.adoc#L68-L78
[present]: https://github.com/KhronosGroup/Vulkan-Samples/blob/6a38c1d909a233a2a5ac26f57e6235d1733aa42c/samples/performance/swapchain_images/README.adoc#L54-L79
[vma]: https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator/blob/0f1a757da579831283413295cc7f3b47eb521c77/README.md
[volk]: https://github.com/zeux/volk/blob/d1d31f1adb443dcfcc11123e54e093d9b612fc29/README.md#L41-L64
[spv]: https://github.com/KhronosGroup/SPIRV-Tools/blob/4276f839c27e956aa71fe0e509b149070c3bfcfa/README.md
[hwc]: https://github.com/ARM-software/libGPUCounters/blob/438edc2d42aa1d96e81c4a91875aa7d109544a0e/README.md
[arm]: https://github.com/ARM-software/vulkan_best_practice_for_mobile_developers/blob/150023cce4797d9db7a28a3b2631fffe4e3820cb/README.md
[g57]: https://github.com/ARM-software/libGPUCounters/blob/438edc2d42aa1d96e81c4a91875aa7d109544a0e/docs/mali-g57_counter_reference.html
[agi]: https://developer.android.com/agi/frame-trace/frame-profiler
[android]: https://source.android.com/docs/core/graphics/implement-vulkan
[swappy]: https://developer.android.com/games/sdk/frame-pacing
[perfetto]: https://perfetto.dev/docs/data-sources/frametimeline
[layers]: https://developer.android.com/ndk/guides/graphics/validation-layer
[g96]: https://www.mediatek.com/products/smartphones/mediatek-helio-g96
[g99]: https://www.mediatek.com/products/smartphones/mediatek-helio-g99
