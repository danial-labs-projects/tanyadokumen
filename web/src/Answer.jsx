import { Fragment } from 'react';

const CITE = /(\[\d{1,2}\])/g;
const BOLD = /(\*\*[^*]+\*\*)/g;

function Inline({ text, onCite, active }) {
  return text.split(CITE).map((part, i) => {
    const m = /^\[(\d{1,2})\]$/.exec(part);
    if (m) {
      const n = Number(m[1]);
      return (
        <button key={i} type="button" className={`cite${active === n ? ' on' : ''}`} onClick={() => onCite(n)} aria-label={`Show source ${n}`}>
          {n}
        </button>
      );
    }
    return part.split(BOLD).map((bit, j) => (
      bit.startsWith('**') && bit.endsWith('**') && bit.length > 4
        ? <strong key={`${i}-${j}`}>{bit.slice(2, -2)}</strong>
        : <Fragment key={`${i}-${j}`}>{bit}</Fragment>
    ));
  });
}

/** Renders the model's short answer: paragraphs, simple "-" lists, **bold** and [n] citations. */
export default function AnswerText({ text, onCite, active }) {
  const blocks = [];
  for (const raw of text.split('\n')) {
    const line = raw.trim();
    if (!line) continue;
    const item = /^(?:[-*•]|\d+[.)])\s+(.*)$/.exec(line);
    const last = blocks[blocks.length - 1];
    if (item) {
      if (last?.type === 'list') last.items.push(item[1]);
      else blocks.push({ type: 'list', items: [item[1]] });
    } else {
      blocks.push({ type: 'p', text: line });
    }
  }
  return blocks.map((b, i) => (
    b.type === 'list'
      ? <ul key={i}>{b.items.map((t, j) => <li key={j}><Inline text={t} onCite={onCite} active={active} /></li>)}</ul>
      : <p key={i}><Inline text={b.text} onCite={onCite} active={active} /></p>
  ));
}
