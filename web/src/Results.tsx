import type { Hit, ImageInfo } from "./api";

const CC_BY_2 = /\/licenses\/by\/2\.0\/?$/;
const isHttps = (url: string | null): url is string => !!url && url.startsWith("https://");

export function Credit({ image }: { image: Pick<ImageInfo, "author" | "licence" | "source_url"> }) {
  if (!image.author || !isHttps(image.source_url)) return null;
  const licence = isHttps(image.licence) ? image.licence : image.source_url;
  return (
    <span className="credit">
      Photo:{" "}
      <a href={image.source_url} target="_blank" rel="noopener noreferrer">
        {image.author}
      </a>{" "}
      (
      <a href={licence} target="_blank" rel="noopener noreferrer">
        {image.licence && CC_BY_2.test(image.licence) ? "CC BY 2.0" : "licence"}
      </a>
      )
    </span>
  );
}

export function Results({
  images,
  marked,
  highlight,
  numbered = false,
}: {
  images: (Hit | ImageInfo)[];
  /** Photos to outline, e.g. those an answer cites. */
  marked?: Set<number>;
  /** One photo to emphasise, e.g. the citation just clicked. */
  highlight?: number | null;
  /** Show each photo's position, which the agent's replies refer to ("results 1 and 4"). */
  numbered?: boolean;
}) {
  if (images.length === 0) return null;
  return (
    <ul className="grid" aria-label="Results">
      {images.map((image, index) => (
        <li
          key={image.id}
          id={`photo-${image.id}`}
          className={`card${marked?.has(image.id) ? " marked" : ""}${highlight === image.id ? " highlight" : ""}`}
        >
          <img
            src={image.thumbnail_url}
            alt={image.caption ?? image.labels.slice(0, 3).join(", ") ?? image.filename}
            loading="lazy"
            width={256}
            height={256}
          />
          <div className="card-body">
            <span>
              {numbered && <span className="position">{index + 1}. </span>}
              {"score" in image && <span className="score">{image.score.toFixed(3)}</span>}
              <span className="muted"> #{image.id}</span>
            </span>
            {image.categories.length > 0 && (
              <span className="tags">{image.categories.slice(0, 3).join(" · ")}</span>
            )}
            {image.caption && <span className="caption">{image.caption}</span>}
            <Credit image={image} />
          </div>
        </li>
      ))}
    </ul>
  );
}
