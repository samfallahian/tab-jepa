import { useEffect, useState } from "react";
import { api } from "../api";
import type { Page } from "../types";
import { formatCell } from "../utils/format";

interface Props {
  jobId: string;
  table: "result" | "uncertainty";
  kinds?: Record<string, string | null>;
}

const PAGE_SIZES = [25, 50, 100, 250];

/** Server-paginated, server-sorted view of a result table. Only one page is ever in the browser. */
export function DataTable({ jobId, table, kinds }: Props) {
  const [pageSize, setPageSize] = useState(50);
  const [pageIndex, setPageIndex] = useState(0);
  const [sort, setSort] = useState<{ column: string; desc: boolean } | null>(null);
  const [page, setPage] = useState<Page | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [jump, setJump] = useState("");

  useEffect(() => {
    setPageIndex(0);
    setSort(null);
  }, [jobId, table]);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    api
      .rows(jobId, { table, offset: pageIndex * pageSize, limit: pageSize, sort: sort?.column, desc: sort?.desc })
      .then((p) => {
        if (!cancelled) {
          setPage(p);
          setError(null);
        }
      })
      .catch((e: Error) => !cancelled && setError(e.message))
      .finally(() => !cancelled && setLoading(false));
    return () => {
      cancelled = true;
    };
  }, [jobId, table, pageIndex, pageSize, sort]);

  const total = page?.total ?? 0;
  const pages = Math.max(1, Math.ceil(total / pageSize));
  // Ascending, then descending, then back to the original row order.
  const cycleSort = (column: string) => {
    setPageIndex(0);
    if (!sort || sort.column !== column) setSort({ column, desc: false });
    else if (!sort.desc) setSort({ column, desc: true });
    else setSort(null);
  };

  if (error) return <p className="error-banner">{error}</p>;
  if (!page) return <p className="muted small">Loading rows…</p>;

  const first = total === 0 ? 0 : pageIndex * pageSize + 1;
  const last = Math.min(total, (pageIndex + 1) * pageSize);

  return (
    <div className={loading ? "datatable is-loading" : "datatable"}>
      <div className="table-scroll tall">
        <table className="grid">
          <thead>
            <tr>
              <th className="rownum" scope="col">
                #
              </th>
              {page.columns.map((column) => {
                const active = sort?.column === column;
                return (
                  <th
                    key={column}
                    scope="col"
                    aria-sort={active ? (sort!.desc ? "descending" : "ascending") : "none"}
                  >
                    <button type="button" className="sort" onClick={() => cycleSort(column)}>
                      <span>{column}</span>
                      {kinds?.[column] && <span className="th-kind">{kinds[column]}</span>}
                      <span className="sort-mark" aria-hidden>
                        {active ? (sort!.desc ? "↓" : "↑") : ""}
                      </span>
                    </button>
                  </th>
                );
              })}
            </tr>
          </thead>
          <tbody>
            {page.rows.map((row, r) => (
              <tr key={page.row_numbers[r]}>
                <td className="rownum">{page.row_numbers[r].toLocaleString()}</td>
                {row.map((cell, c) => {
                  const imputed = page.imputed?.[r]?.[c] ?? false;
                  const isNull = cell === null;
                  const className = [
                    typeof cell === "number" ? "num-cell" : "",
                    imputed ? "imputed" : "",
                    isNull ? "null-cell" : "",
                  ]
                    .filter(Boolean)
                    .join(" ");
                  return (
                    <td key={c} className={className || undefined} title={imputed ? "Filled by the model" : undefined}>
                      {isNull ? "∅" : formatCell(cell)}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="pager">
        <span className="small muted">
          Rows {first.toLocaleString()}–{last.toLocaleString()} of {total.toLocaleString()}
          {sort ? `, sorted by ${sort.column} ${sort.desc ? "descending" : "ascending"}` : ""}
        </span>
        <span className="pager-controls">
          <label className="small">
            <select
              value={pageSize}
              aria-label="Rows per page"
              onChange={(e) => {
                setPageSize(Number(e.target.value));
                setPageIndex(0);
              }}
            >
              {PAGE_SIZES.map((n) => (
                <option key={n} value={n}>
                  {n} per page
                </option>
              ))}
            </select>
          </label>
          <button type="button" className="icon-button" disabled={pageIndex === 0} onClick={() => setPageIndex(0)} aria-label="First page">
            «
          </button>
          <button type="button" className="icon-button" disabled={pageIndex === 0} onClick={() => setPageIndex((p) => p - 1)} aria-label="Previous page">
            ‹
          </button>
          <form
            className="jump"
            onSubmit={(e) => {
              e.preventDefault();
              const target = Number(jump);
              if (Number.isInteger(target) && target >= 1 && target <= pages) setPageIndex(target - 1);
              setJump("");
            }}
          >
            <input
              aria-label="Go to page"
              inputMode="numeric"
              placeholder={String(pageIndex + 1)}
              value={jump}
              onChange={(e) => setJump(e.target.value)}
            />
            <span className="small muted">of {pages.toLocaleString()}</span>
          </form>
          <button type="button" className="icon-button" disabled={pageIndex >= pages - 1} onClick={() => setPageIndex((p) => p + 1)} aria-label="Next page">
            ›
          </button>
          <button type="button" className="icon-button" disabled={pageIndex >= pages - 1} onClick={() => setPageIndex(pages - 1)} aria-label="Last page">
            »
          </button>
        </span>
      </div>
    </div>
  );
}
