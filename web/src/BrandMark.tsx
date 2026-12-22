// Retro pixel-art magnifying glass logomark (16x16 grid, crisp edges).
export function BrandMark() {
  return (
    <svg
      className='brand-logo'
      width='16'
      height='16'
      viewBox='0 0 16 16'
      shapeRendering='crispEdges'
      aria-hidden='true'
    >
      <path
        className='brand-logo-glass'
        d='M4 2h4v1h-4zM3 3h1v1h-1zM6 3h3v1h-3zM2 4h1v1h-1zM4 4h6v1h-6zM2 5h1v1h-1zM4 5h6v1h-6zM2 6h8v1h-8zM2 7h8v1h-8zM3 8h6v1h-6zM4 9h4v1h-4z'
      />
      <path
        className='brand-logo-glint'
        d='M4 3h2v1h-2zM3 4h1v1h-1zM3 5h1v1h-1z'
      />
      <path
        className='brand-logo-ring'
        d='M4 0h4v1h-4zM2 1h8v1h-8zM1 2h3v1h-3zM8 2h3v1h-3zM1 3h2v1h-2zM9 3h2v1h-2zM0 4h2v1h-2zM10 4h2v1h-2zM0 5h2v1h-2zM10 5h2v1h-2zM0 6h2v1h-2zM10 6h2v1h-2zM0 7h2v1h-2zM10 7h2v1h-2zM1 8h2v1h-2zM9 8h2v1h-2zM1 9h3v1h-3zM8 9h3v1h-3zM2 10h8v1h-8zM4 11h4v1h-4z'
      />
      <path
        className='brand-logo-handle'
        d='M10 10h2v1h-2zM10 11h3v1h-3zM11 12h3v1h-3zM12 13h3v1h-3zM13 14h3v1h-3zM14 15h2v1h-2z'
      />
    </svg>
  )
}
