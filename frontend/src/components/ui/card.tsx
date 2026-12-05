import type { HTMLAttributes } from 'react'
import { cn } from '@/lib/utils'
export function Card({className,...props}: HTMLAttributes<HTMLDivElement>) { return <div className={cn('rounded-xl border border-[#dde5e4] bg-white shadow-[0_2px_12px_rgba(29,59,58,.035)]',className)} {...props}/> }
