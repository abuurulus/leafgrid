# Direct Android APK Release Guide (GitHub Releases)

LeafGrid includes an automated GitHub Actions workflow at **`.github/workflows/android-apk-release.yml`** that builds an installable **`.apk`** and attaches it to **GitHub Releases** so anyone can tap the link and install it on an Android phone with no account or tester app needed.

## Steps
1. **Push this app to GitHub** using the **GitHub** button in AI Studio (for example to `https://github.com/abuurulus/leafgrid`).
2. Open your repository on GitHub → click the **Actions** tab → select **Build & Publish Android APK Release**.
3. Click **Run workflow** (or push a version tag such as `git tag v2.1.0 && git push origin v2.1.0`).
   - Optionally replace `app_url` with your own 24/7 Render deployment URL (`render.yaml` is already included).
4. Once the workflow finishes (~3–4 minutes), open **Releases** on the right side of your GitHub repository.
5. Share or tap **`LeafGrid-v2.1.0.apk`** on your Android phone to download and install directly.
