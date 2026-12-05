import * as DialogPrimitive from '@radix-ui/react-dialog'
import { X } from 'lucide-react'
import type { ReactNode } from 'react'
export function Dialog({open,onOpenChange,children}: {open:boolean,onOpenChange:(open:boolean)=>void,children:ReactNode}) {return <DialogPrimitive.Root open={open} onOpenChange={onOpenChange}>{children}</DialogPrimitive.Root>}
export function DialogContent({title,children,wide=false,actions}: {title:string,children:ReactNode,wide?:boolean,actions?:ReactNode}) {return <DialogPrimitive.Portal><DialogPrimitive.Overlay className="dialog-overlay"/><DialogPrimitive.Content className={'dialog-content '+(wide?'dialog-wide':'')}><div className="dialog-title"><DialogPrimitive.Title>{title}</DialogPrimitive.Title><div className="dialog-title-actions">{actions}<DialogPrimitive.Close aria-label="Close"><X size={18}/></DialogPrimitive.Close></div></div>{children}</DialogPrimitive.Content></DialogPrimitive.Portal>}
