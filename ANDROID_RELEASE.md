# Direct Android APK Release Guide (GitHub Releases)

LeafGrid includes an automated GitHub Actions workflow at **`.github/workflows/android-apk-release.yml`** that builds an installable **`.apk`** and attaches it to **GitHub Releases** so anyone can tap the link and install it on an Android phone with no account or tester app needed.

## Fastest Option (No APK Reinstalls Ever)
Open **`https://leafgrid-5apa.onrender.com/`** in Chrome on Android, tap the menu (`⋮`), and select **Install app** / **Add to Home screen**. It installs LeafGrid as a full-screen app icon and updates automatically whenever Render redeploys.

## Direct Android APK (Also Auto-Updates from Render)
The APK wraps **`https://leafgrid-5apa.onrender.com`**, so once installed you do **not** need to reinstall the APK when you push web or model updates to GitHub/Render.

1. Push updates to `https://github.com/abuurulus/leafgrid`.
2. Open **Actions** → **Build & Publish Android APK Release** → **Run workflow** (or push a version tag such as `git tag v2.1.1 && git push origin v2.1.1`).
3. When the workflow finishes (~2–3 minutes), open **Releases** on GitHub.
4. Tap **`LeafGrid-v2.1.1.apk`** on your Android phone to download and install.
