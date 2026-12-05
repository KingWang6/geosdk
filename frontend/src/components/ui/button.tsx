import * as React from 'react'
import { cva, type VariantProps } from 'class-variance-authority'
import { cn } from '@/lib/utils'

const buttonVariants = cva('inline-flex items-center justify-center gap-2 whitespace-nowrap rounded-lg text-sm font-medium transition-colors disabled:pointer-events-none disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-400', {
  variants: {
    variant: {
      default: 'bg-[#166a72] text-white hover:bg-[#115660]',
      outline: 'border border-[#d7dfdf] bg-white text-[#203638] hover:bg-[#f2f7f6]',
      ghost: 'text-[#486366] hover:bg-[#edf4f3]',
    },
    size: { default: 'h-10 px-4 py-2', sm: 'h-8 px-3', icon: 'h-9 w-9' },
  }, defaultVariants: { variant: 'default', size: 'default' },
})
export interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement>, VariantProps<typeof buttonVariants> {}
export const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(({ className, variant, size, ...props }, ref) => <button ref={ref} className={cn(buttonVariants({ variant, size }), className)} {...props} />)
Button.displayName = 'Button'
