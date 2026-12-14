// Local shadcn/ui Card layout primitives.
export function Card({ children, ...props }) {
  return <section className="rounded-2xl border border-slate-700/70 bg-slate-900 p-5 sm:p-7" {...props}>{children}</section>;
}

export function CardHeader({ children }) {
  return <header className="mb-6 space-y-2">{children}</header>;
}

export function CardTitle({ children }) {
  return <h2 className="text-2xl font-semibold tracking-tight">{children}</h2>;
}
