# Vulkan compatibility on Android

All four games use Android's Vulkan loader. The renderer picks the first GPU with Vulkan 1.1+, a graphics queue that supports presentation, swapchain support and a usable sampled depth/stencil format. It does not install or switch drivers. Vulkan 1.0 is below both the manifest requirement and the shader compiler target.

## Xbox (SH2 and SH4)

`engine/video/xbox/vk_backend.cpp` selects a native path once at device creation. The effective API is the lower of the loader and device versions, capped at 1.3. Check `vulkan: Xbox standalone` in the game log.

| Effective API | Renderer | Synchronization |
| --- | --- | --- |
| 1.1 | `vk11`: render passes and framebuffers | Legacy barriers and fences |
| 1.2 | `vk11` | Legacy barriers, core timeline if supported |
| 1.3 | `vk13-sync2`: dynamic rendering | Batched colour/depth image barriers and core timeline |

Incomplete 1.3 features or dispatch fall back to `vk11`. The Android loader resolves newer entry points at runtime. Driver cache files are separate for the two paths and checked against the device and pipeline cache UUID. Vertex fetch uses the existing float conversion if a guest stream needs a format missing `VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT`.

`compat=mali-g57-vk11` identifies the reported Arm driver `08001000`. Only this profile isolates streaming textures by frame slot and records their copies inline. A full clear followed by drawing still uses `LOAD_OP_CLEAR`; a pending clear with no draw is emitted as a transfer instead. The clear-only issue was [reported on other Mali drivers](https://github.com/hrydgard/ppsspp/blob/master/Common/GPU/Vulkan/VulkanQueueRunner.cpp); its impact here needs phone verification.

On all Xbox Vulkan paths, the render thread finishes the batch that reads guest vertices and textures before processing the present batch. This lets the game reuse those resources while swapchain acquisition is blocked. The front surface stays busy through presentation; GPU resources still follow their normal fence or timeline lifetimes.

### Xbox world and movie compatibility

- `world=float4-auto-v1` on the affected driver converts programmable triangle streams to float4 with local indices before GPU execution. This includes depth-off programs over eight instructions or reading the viewport offset. Short depth-off screen shaders and movie draws keep GPU execution. For SH2/SH4, elements whose Vulkan fetch would extend past the end of the last vertex use the SDK conversion too.
- `world=cpu-nv2a-v1` is a session fallback. An explicit pipeline failure retries the draw. For silent failures, require at least three candidate draws per sampled frame and three nearly constant neutral grids at the same level spanning at least 24 presents, with gaps no longer than 90 presents. Ignore movie frames. Prefer a sampled intermediate over the final image so subtitles do not mask a flat world. This is a heuristic: a long intentional flat scene can also trigger it. The CPU runs guest vertex instructions; the Vulkan vertex epilogue, pixel combiners, rasterization and depth tests still run on GPU. This can cost CPU time. Other drivers start and stay on `world=gpu`.
- SH2 and SH4: `build.sh` generates CPU specializations for vertex programs in each local XBE. A draw must match the complete instruction stream, including the end marker. Modified or assembled programs without a match still use the interpreter. The two paths share instruction semantics and disable floating-point contraction in this translation unit. `aot_vs` counts specialized draws within `cpu_vs`; compare them alongside `perf:` recording time and resource waits. The optimization is only used after CPU recovery, not on the normal GPU path.
- SH4 tracks the texture returned by the guest XMV player (`video=12`), including repeated frames and close/skip. The renderer snapshots the address with the draw state and excludes that texture from stale render-target and depth-copy lookups. Packed movies use `video=24` or `25`. An ordinary BGRA target is not an XMV frame.
- Xbox shadow and downsampling helpers reference their own texture and sampler bindings directly. The source hashes and v2 pipeline history prevent old helper modules from being warmed for these draws.
- In verbose mode a normal burst samples six consecutive presents every 125 frames. Suspected flat geometry requests faster follow-up. `slot` and `image` are independent. `luma_span` is the target grid's luminance range, `world_vs` counts eligible draws, `cpu_vs` counts fallback draws, and `verts`, `inside`, `nonfinite` describe sampled CPU vertex output. `inside` is only a guest-frame bounds check, not a count of visible fragments.

On this profile `gpu-probe:` compares sparse RGB ranges from CPU video decode (`decoded`), the first eligible large intermediate colour target (`scene`) and the game image before presentation (`target`). `-1` means that stage was not sampled. These are different stages and can contain different content. Check the opening movie **and** the subsequent subtitled scene. A single flat range can be an intentional fade.

Native references: [Arm mobile samples](https://github.com/ARM-software/vulkan_best_practice_for_mobile_developers), [Khronos render passes](https://github.com/KhronosGroup/Vulkan-Samples/tree/main/samples/performance/render_passes), [pipeline barriers](https://github.com/KhronosGroup/Vulkan-Samples/tree/main/samples/performance/pipeline_barriers), [synchronization examples](https://github.com/KhronosGroup/Vulkan-Guide/blob/main/chapters/synchronization_examples.adoc) and [dynamic rendering](https://github.com/KhronosGroup/Vulkan-Samples/tree/main/samples/extensions/dynamic_rendering).

## PC (SH3 and Chaos Legion)

Read `GPU:`, `vulkan: driver=` (when available), and `vulkan: profile=` in the game log. The profile line shows the effective API capped by the loader, device and engine. `dyn13` means extended dynamic pipeline state, not dynamic rendering.

| Effective API | Rendering | Synchronization |
| --- | --- | --- |
| 1.1 | Render passes | Fences |
| 1.2, stock Mali/Adreno/PowerVR | Render passes | Timeline when supported, otherwise fences |
| 1.2, other drivers including identified PanVK/Turnip | KHR dynamic rendering when supported, otherwise passes | Timeline when supported, otherwise fences |
| 1.3 | Core dynamic rendering when supported, otherwise passes | Timeline when supported, otherwise fences |

`PickDevice` checks D24S8, D32S8, then D16S8 with the actual target usage flags. `CreateDevice` retries once with only the swapchain extension if optional setup is rejected. A missing optional rendering or synchronization function falls back independently. A runtime `-4` (`VK_ERROR_DEVICE_LOST`) is a different failure: the fence reporting it does not identify the offending draw.

## Device testing

For the case where SH2 shows the map but the world stays black, see the [Mali-G57 capture analysis and native Vulkan audit](MALI_G57_VULKAN_RESEARCH.md).

Record the SoC, Android version, build and startup lines. Use the same save, render scale and filter across builds. Check the first movie-to-gameplay transition in SH2, first rendered room in SH4, and resume after backgrounding. For black video with working audio, include `SH4 present:` and acquire timeout lines if logged; for SH2 loss, keep the `gpu-diag:` submissions preceding the error. Software Vulkan tests do not establish mobile-driver stability or FPS.

## Reference implementations

- [DuckStation: mobile driver exceptions](https://github.com/stenzek/duckstation/blob/7bb58f6f2d8611c245cbf02a1313f16e12c9903b/src/util/vulkan_device.cpp#L336-L353). Here the conservative policy applies to extension-based rendering, retaining the 1.3 core path.
- [PPSSPP: Vulkan extension dependencies](https://github.com/hrydgard/ppsspp/blob/0dfe44b313d0b2c54d5ec82a7502b4b6492f6910/Common/GPU/Vulkan/VulkanContext.cpp#L759-L779). Vulkan 1.1 avoids the optional dynamic-rendering dependency chain entirely.
- [Dolphin: driver-specific workarounds](https://github.com/dolphin-emu/dolphin/blob/eb282819b2cf1a1fe8dcfa58a36354a777b3c0d0/Source/Core/VideoCommon/DriverDetails.cpp#L225-L252). Its depth-clear and readback cases are test leads, not proof of identical bugs here.
- [xemu: Xbox NV2A Vulkan baseline](https://github.com/xemu-project/xemu/blob/aebf21894f2b7260e736827943f7e1d8d9b041bd/hw/xbox/nv2a/pgraph/vk/instance.c#L160-L184). Check the loader version before instance creation.
