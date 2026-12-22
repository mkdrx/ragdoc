import type { ReactNode } from 'react'

// Minimal Markdown for model answers: paragraphs, "-"/"*" bullet lists,
// numbered lists, **bold**, *italic*/_italic_ and `code`. It builds React
// elements (never HTML strings), so answer text can't inject markup.
// Anything else (headings, tables, links) is shown as plain text.

type Block =
  | { kind: 'p'; lines: string[] }
  | { kind: 'ul' | 'ol'; items: string[] }

const BULLET = /^\s*[-*+]\s+(.*)$/
const NUMBERED = /^\s*\d+[.)]\s+(.*)$/
const HEADING = /^\s*#{1,6}\s+(.*)$/

function parseBlocks(text: string): Block[] {
  const blocks: Block[] = []
  for (const raw of text.replace(/\r\n?/g, '\n').split('\n')) {
    const line = raw.trimEnd()
    const last = blocks[blocks.length - 1]
    const bullet = BULLET.exec(line)
    const numbered = bullet ? null : NUMBERED.exec(line)
    const item = bullet ?? numbered
    if (item) {
      const kind = bullet ? 'ul' : 'ol'
      if (last?.kind === kind) last.items.push(item[1])
      else blocks.push({ kind, items: [item[1]] })
    } else if (!line.trim()) {
      blocks.push({ kind: 'p', lines: [] }) // blank line ends the block
    } else if (last && last.kind !== 'p' && /^\s+/.test(raw)) {
      // Indented continuation of the previous list item.
      last.items[last.items.length - 1] += ' ' + line.trim()
    } else {
      const heading = HEADING.exec(line)
      const content = heading ? `**${heading[1]}**` : line
      if (last?.kind === 'p' && last.lines.length && !heading) {
        last.lines.push(content)
      } else {
        blocks.push({ kind: 'p', lines: [content] })
      }
    }
  }
  return blocks.filter((b) => (b.kind === 'p' ? b.lines.length : true))
}

// `code`, **bold**, *italic* / _italic_ (code first so its content stays raw).
const INLINE = /`([^`]+)`|\*\*(.+?)\*\*|(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])|(?<!\w)_(?!\s)(.+?)(?<!\s)_(?!\w)/g

function renderInline(text: string): ReactNode[] {
  const out: ReactNode[] = []
  let last = 0
  for (const m of text.matchAll(INLINE)) {
    const i = m.index
    if (i > last) out.push(text.slice(last, i))
    const key = out.length
    if (m[1] !== undefined) out.push(<code key={key}>{m[1]}</code>)
    else if (m[2] !== undefined)
      out.push(<strong key={key}>{renderInline(m[2])}</strong>)
    else out.push(<em key={key}>{renderInline(m[3] ?? m[4])}</em>)
    last = i + m[0].length
  }
  if (last < text.length) out.push(text.slice(last))
  return out
}

export function Markdown({
  text,
  className
}: {
  text: string
  className?: string
}) {
  return (
    <div className={className}>
      {parseBlocks(text).map((block, i) => {
        if (block.kind === 'p') {
          return (
            <p key={i}>
              {block.lines.map((line, j) => (
                <span key={j}>
                  {j > 0 && <br />}
                  {renderInline(line)}
                </span>
              ))}
            </p>
          )
        }
        const List = block.kind
        return (
          <List key={i}>
            {block.items.map((item, j) => (
              <li key={j}>{renderInline(item)}</li>
            ))}
          </List>
        )
      })}
    </div>
  )
}
