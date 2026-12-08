/** Presentation only. Selection, sorting and API references keep the internal ID. */
export function displayDetectionId(id: number | string) {
  const value = Number(id)
  return Number.isFinite(value) ? value + 1 : id
}
