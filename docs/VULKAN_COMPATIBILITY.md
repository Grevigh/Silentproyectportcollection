# Vulkan compatibility on Android

All four games use Android's Vulkan loader. The renderer picks the first GPU with Vulkan 1.1+, a graphics queue that supports presentation, swapchain support and a usable sampled depth/stencil format. It does not install or switch drivers. Vulkan 1.0 is below both the manifest requirement and the shader compiler target.

## Automatic paths

Read `GPU:`, `vulkan: driver=` (when available), and `vulkan: profile=` in the game log. The profile line shows the effective API capped by the loader, device and engine. `dyn13` means extended dynamic pipeline state, not dynamic rendering.

| Effective API | Rendering | Synchronization |
| --- | --- | --- |
| 1.1 | Render passes | Fences |
| 1.2, stock Mali/Adreno/PowerVR | Render passes | Timeline when supported, otherwise fences |
| 1.2, other drivers including identified PanVK/Turnip | KHR dynamic rendering when supported, otherwise passes | Timeline when supported, otherwise fences |
| 1.3 | Core dynamic rendering when supported, otherwise passes | Timeline when supported, otherwise fences |

`PickDevice` checks D24S8, D32S8, then D16S8 with the actual target usage flags. `CreateDevice` retries once with only the swapchain extension if optional setup is rejected. A missing optional rendering or synchronization function falls back independently. A runtime `-4` (`VK_ERROR_DEVICE_LOST`) is a different failure: the fence reporting it does not identify the offending draw.

## Device testing

Record the SoC, Android version, build and startup lines. Use the same save, render scale and filter across builds. Check the first movie-to-gameplay transition in SH2, first rendered room in SH4, and resume after backgrounding. For black video with working audio, include `SH4 present:` and acquire timeout lines if logged; for SH2 loss, keep the `gpu-diag:` submissions preceding the error. Software Vulkan tests do not establish mobile-driver stability or FPS.

## Reference implementations

- [DuckStation: mobile driver exceptions](https://github.com/stenzek/duckstation/blob/7bb58f6f2d8611c245cbf02a1313f16e12c9903b/src/util/vulkan_device.cpp#L336-L353). Here the conservative policy applies to extension-based rendering, retaining the 1.3 core path.
- [PPSSPP: Vulkan extension dependencies](https://github.com/hrydgard/ppsspp/blob/0dfe44b313d0b2c54d5ec82a7502b4b6492f6910/Common/GPU/Vulkan/VulkanContext.cpp#L759-L779). Vulkan 1.1 avoids the optional dynamic-rendering dependency chain entirely.
- [Dolphin: driver-specific workarounds](https://github.com/dolphin-emu/dolphin/blob/eb282819b2cf1a1fe8dcfa58a36354a777b3c0d0/Source/Core/VideoCommon/DriverDetails.cpp#L225-L252). Its depth-clear and readback cases are test leads, not proof of identical bugs here.
- [xemu: Xbox NV2A Vulkan baseline](https://github.com/xemu-project/xemu/blob/aebf21894f2b7260e736827943f7e1d8d9b041bd/hw/xbox/nv2a/pgraph/vk/instance.c#L160-L184). Check the loader version before instance creation.
