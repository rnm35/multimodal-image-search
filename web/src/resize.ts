// Shrink a chosen photo in the browser before it is uploaded. The search model squashes
// every image to 224 x 224 and the caption model to 384, so 640 px on the long side loses
// nothing either uses, keeps uploads small on slow connections, and stays far below
// Lambda's 6 MB request limit.

export const MAX_SIDE = 640;

/** The scaled size, keeping the aspect ratio; never enlarges. */
export function fitWithin(width: number, height: number, max = MAX_SIDE): [number, number] {
  const scale = Math.min(1, max / Math.max(width, height));
  return [Math.max(1, Math.round(width * scale)), Math.max(1, Math.round(height * scale))];
}

export async function resizeImage(file: File, max = MAX_SIDE): Promise<Blob> {
  const bitmap = await createImageBitmap(file);
  try {
    const [width, height] = fitWithin(bitmap.width, bitmap.height, max);
    if (width === bitmap.width && height === bitmap.height && file.size < 1_000_000) {
      return file; // already small enough: send as chosen
    }
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext("2d");
    if (!context) return file;
    context.imageSmoothingQuality = "high";
    context.drawImage(bitmap, 0, 0, width, height);
    const blob = await new Promise<Blob | null>((resolve) =>
      canvas.toBlob(resolve, "image/jpeg", 0.9),
    );
    return blob ?? file;
  } finally {
    bitmap.close();
  }
}
