#!/usr/bin/env bash
# One-time setup in a GitHub Codespace: JDK 17, Android SDK, Gradle 8.5 (+wrapper), python venv support for Chaquopy.
set -euo pipefail
cd "$(dirname "$0")/.."
SDK="$HOME/android-sdk"; GRADLE_VER=8.5

echo "== 1/4  JDK 17 + python venv"
sudo apt-get update -y -qq
sudo apt-get install -y -qq openjdk-17-jdk-headless unzip curl python3-venv python3-pip
JH="$(dirname "$(dirname "$(readlink -f "$(command -v javac)")")")"
[ -d /usr/lib/jvm/java-17-openjdk-amd64 ] && JH=/usr/lib/jvm/java-17-openjdk-amd64

echo "== 2/4  Android SDK (platform 34, build-tools 34.0.0)"
if [ ! -x "$SDK/cmdline-tools/latest/bin/sdkmanager" ]; then
  mkdir -p "$SDK/cmdline-tools"
  curl -fsSL -o /tmp/clt.zip https://dl.google.com/android/repository/commandlinetools-linux-11076708_latest.zip
  rm -rf /tmp/clt && unzip -q -o /tmp/clt.zip -d /tmp/clt
  rm -rf "$SDK/cmdline-tools/latest" && mv /tmp/clt/cmdline-tools "$SDK/cmdline-tools/latest"
fi
export JAVA_HOME="$JH" ANDROID_HOME="$SDK" ANDROID_SDK_ROOT="$SDK"
yes | "$SDK/cmdline-tools/latest/bin/sdkmanager" --licenses >/dev/null || true
"$SDK/cmdline-tools/latest/bin/sdkmanager" "platform-tools" "platforms;android-34" "build-tools;34.0.0"

echo "== 3/4  Gradle $GRADLE_VER"
if [ ! -x "$HOME/gradle-$GRADLE_VER/bin/gradle" ]; then
  curl -fsSL -o /tmp/gradle.zip "https://services.gradle.org/distributions/gradle-$GRADLE_VER-bin.zip"
  unzip -q -o /tmp/gradle.zip -d "$HOME"
fi
if [ ! -f gradlew ]; then
  rm -rf /tmp/gw && mkdir /tmp/gw && touch /tmp/gw/settings.gradle
  (cd /tmp/gw && "$HOME/gradle-$GRADLE_VER/bin/gradle" wrapper --gradle-version "$GRADLE_VER" --no-daemon -q)
  cp -r /tmp/gw/gradlew /tmp/gw/gradlew.bat /tmp/gw/gradle .
  chmod +x gradlew
fi

echo "== 4/4  environment file (~/.hdrenv)"
cat > "$HOME/.hdrenv" <<ENV
export JAVA_HOME="$JH"
export ANDROID_HOME="$SDK"
export ANDROID_SDK_ROOT="$SDK"
export PATH="\$JAVA_HOME/bin:\$ANDROID_HOME/cmdline-tools/latest/bin:\$ANDROID_HOME/platform-tools:\$HOME/gradle-$GRADLE_VER/bin:\$PATH"
ENV
echo "setup selesai. Lanjut: bash scripts/build.sh"
