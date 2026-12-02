import type { Schedule } from "./api";

export const WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"];

function clock(time: string): string {
  const [h, m] = time.split(":").map(Number);
  return new Date(2000, 0, 1, h, m).toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" });
}

/** "Every day at ~9:00 AM". The ~ is honest: the scheduler checks every 30 seconds. */
export function describeSchedule(s: Schedule): string {
  if (s.kind === "hourly") return `Every hour at :${s.time.split(":")[1]}`;
  if (s.kind === "weekdays") return `Weekdays at ~${clock(s.time)}`;
  if (s.kind === "weekly") return `Every ${WEEKDAYS[s.weekday]} at ~${clock(s.time)}`;
  return `Every day at ~${clock(s.time)}`;
}

/** "Dec 3, 2026, 9:00 AM" */
export function formatWhen(iso: string): string {
  return new Date(iso).toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    year: "numeric",
    hour: "numeric",
    minute: "2-digit",
  });
}
