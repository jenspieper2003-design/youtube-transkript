// Kamerazugriff und Frame-Extraktion.
// Der Server bekommt rohe RGB-Bytes in kleiner Auflösung -- das spart
// Bandbreite und der Server braucht keinen JPEG-Decoder.

export class CameraSource {
  constructor(video, width = 192, height = 144) {
    this.video = video;
    this.canvas = document.createElement('canvas');
    this.ctx = this.canvas.getContext('2d', { willReadFrequently: true });
    this.rgb = null;
    this.stream = null;
    this.setSize(width, height);
  }

  setSize(width, height) {
    this.width = width;
    this.height = height;
    this.canvas.width = width;
    this.canvas.height = height;
    this.rgb = new Uint8Array(width * height * 3);
  }

  static async listCameras() {
    if (!navigator.mediaDevices?.enumerateDevices) return [];
    const devices = await navigator.mediaDevices.enumerateDevices();
    return devices.filter((d) => d.kind === 'videoinput');
  }

  async start(deviceId) {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error(
        'Kamerazugriff nicht verfügbar. Die Seite muss über http://localhost '
        + 'oder https:// geöffnet werden.',
      );
    }
    this.stop();
    this.stream = await navigator.mediaDevices.getUserMedia({
      video: deviceId
        ? { deviceId: { exact: deviceId } }
        : { facingMode: { ideal: 'environment' }, width: { ideal: 1280 } },
      audio: false,
    });
    this.video.srcObject = this.stream;
    await this.video.play();
    await new Promise((resolve) => {
      if (this.video.videoWidth) resolve();
      else this.video.addEventListener('loadedmetadata', resolve, { once: true });
    });
    return this.stream.getVideoTracks()[0]?.getSettings() ?? {};
  }

  stop() {
    this.stream?.getTracks().forEach((track) => track.stop());
    this.stream = null;
    this.video.srcObject = null;
  }

  get running() {
    return Boolean(this.stream) && this.video.readyState >= 2;
  }

  /** Aktuellen Frame als RGB-Bytes (ohne Alpha) liefern. */
  grab() {
    if (!this.running) return null;
    this.ctx.drawImage(this.video, 0, 0, this.width, this.height);
    const { data } = this.ctx.getImageData(0, 0, this.width, this.height);
    const rgb = this.rgb;
    for (let i = 0, j = 0; j < rgb.length; i += 4, j += 3) {
      rgb[j] = data[i];
      rgb[j + 1] = data[i + 1];
      rgb[j + 2] = data[i + 2];
    }
    return rgb;
  }

  /** Horizontaler Blickwinkel, falls die Kamera ihn meldet. */
  fieldOfView() {
    const settings = this.stream?.getVideoTracks()[0]?.getSettings?.() ?? {};
    return typeof settings.zoom === 'number' && settings.zoom > 0 ? 60 / settings.zoom : 60;
  }
}
