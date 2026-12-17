import { useEffect, useState } from "react";
import { type Stats, stats } from "./api";

const fmt = (n: number) => n.toLocaleString("en-GB");
const tidy = (name: string) => name.replace(/^https:\/\/creativecommons\.org\/licenses\/by\/2\.0\/$/, "CC BY 2.0");

function Table({ title, counts, total }: { title: string; counts: Record<string, number>; total: number }) {
  const rows = Object.entries(counts).sort((a, b) => b[1] - a[1]);
  return (
    <section className="panel">
      <h2>{title}</h2>
      <table>
        <tbody>
          {rows.map(([name, n]) => (
            <tr key={name}>
              <th scope="row">{tidy(name)}</th>
              <td className="num">{fmt(n)}</td>
              <td className="num muted">{((100 * n) / total).toFixed(1)}%</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}

export function StatsPage() {
  const [data, setData] = useState<Stats | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    stats().then(setData, (e: unknown) => setError(e instanceof Error ? e.message : String(e)));
  }, []);

  if (error) return <p className="status error">{error}</p>;
  if (!data) return <p className="status">Loading…</p>;
  const { median_size, captioned: _captioned, ...shapes } = data.shapes;
  const ingest = data.ingest;
  return (
    <>
      <p className="status">
        {fmt(data.images)} photos · median size {median_size ? median_size.join(" × ") : "?"} px
      </p>
      <div className="panels">
        {ingest && (
          <Table
            title={`Ingest (of ${fmt(ingest.manifest)} chosen)`}
            total={ingest.manifest}
            counts={{
              indexed: ingest.indexed,
              "dropped as unsafe": ingest.unsafe,
              "dropped as duplicates": ingest.duplicates,
              "failed to download": Object.values(ingest.failed ?? {}).reduce((a, b) => a + b, 0),
            }}
          />
        )}
        {data.categories && (
          <Table title="Categories (a photo can be in several)" counts={data.categories.counts} total={data.images} />
        )}
        <Table
          title={`Colours (at least ${100 * data.colours.min_fraction}% of the photo)`}
          counts={data.colours.counts}
          total={data.images}
        />
        <Table title="Shape" counts={shapes as Record<string, number>} total={data.images} />
        <Table title="Licences" counts={data.licences} total={data.images} />
      </div>
    </>
  );
}
