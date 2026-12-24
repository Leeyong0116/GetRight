import { useState } from 'react'
import { Pencil, Scale, SquarePen, Trash2 } from 'lucide-react'
import { Input } from '@/components/ui/input'
import {
  Sidebar,
  SidebarContent,
  SidebarFooter,
  SidebarGroup,
  SidebarGroupLabel,
  SidebarHeader,
  SidebarMenu,
  SidebarMenuAction,
  SidebarMenuButton,
  SidebarMenuItem,
  useSidebar,
} from '@/components/ui/sidebar'
import { MAX_TITLE_CHARS, conversationName, groupByDate, type Conversation } from '@/state/history'

type AppSidebarProps = {
  conversations: Conversation[] // newest first
  activeId: string | null
  onSelect: (id: string) => void
  onNew: () => void
  onRename: (id: string, name: string) => void
  onDelete: (id: string) => void
}

// Left sidebar: New conversation and the browser-only history, one entry per conversation
// (named after its first question; follow-ups since 2026-11-30), grouped by the day of the last question.
// Rename and delete added at the author's request 2026-12-19 (the 2026-11-01 rule had left them out).
export function AppSidebar({ conversations, activeId, onSelect, onNew, onRename, onDelete }: AppSidebarProps) {
  const { isMobile, setOpenMobile } = useSidebar()
  const [editingId, setEditingId] = useState<string | null>(null)
  const groups = groupByDate(conversations)

  // History lives only in this browser, so a deleted conversation cannot be brought back: ask first.
  function remove(id: string, name: string) {
    if (window.confirm(`Delete "${name.slice(0, 60)}"? This cannot be undone.`)) onDelete(id)
  }

  function choose(action: () => void) {
    action()
    if (isMobile) setOpenMobile(false) // on a phone the sidebar is a drawer; close it after a choice
  }

  return (
    <Sidebar>
      <SidebarHeader className="gap-3 p-3">
        <div className="flex items-center gap-2 px-2 pt-1">
          <Scale className="size-5" aria-hidden />
          <span className="text-base font-semibold tracking-tight">GetRight</span>
        </div>
        <SidebarMenu>
          <SidebarMenuItem>
            <SidebarMenuButton onClick={() => choose(onNew)}>
              <SquarePen aria-hidden />
              <span>New conversation</span>
            </SidebarMenuButton>
          </SidebarMenuItem>
        </SidebarMenu>
      </SidebarHeader>

      <SidebarContent>
        <nav aria-label="Question history">
          {groups.length === 0 ? (
            <SidebarGroup>
              <SidebarGroupLabel>History</SidebarGroupLabel>
              <p className="px-2 py-1 text-xs text-sidebar-foreground/60">Your questions will appear here.</p>
            </SidebarGroup>
          ) : groups.map(([label, items]) => (
            <SidebarGroup key={label}>
              <SidebarGroupLabel>{label}</SidebarGroupLabel>
              <SidebarMenu aria-label={label}>
                {items.map((conversation) => {
                  const name = conversationName(conversation)
                  return (
                    <SidebarMenuItem key={conversation.id}>
                      {editingId === conversation.id ? (
                        // One save path: Enter and clicking away both blur; Escape puts the old name back first.
                        <Input autoFocus defaultValue={name} maxLength={MAX_TITLE_CHARS} aria-label="Conversation name"
                               className="h-8"
                               onKeyDown={(e) => {
                                 if (e.key === 'Escape') e.currentTarget.value = name
                                 if (e.key === 'Enter' || e.key === 'Escape') e.currentTarget.blur()
                               }}
                               onBlur={(e) => { onRename(conversation.id, e.currentTarget.value); setEditingId(null) }} />
                      ) : (
                        <>
                          <SidebarMenuButton
                            isActive={conversation.id === activeId}
                            aria-current={conversation.id === activeId ? 'page' : undefined}
                            title={name}
                            className="group-has-data-[sidebar=menu-action]/menu-item:pr-14" // room for two actions
                            onClick={() => choose(() => onSelect(conversation.id))}
                          >
                            <span className="truncate">{name.slice(0, 60)}</span>
                          </SidebarMenuButton>
                          {/* Shown on hover or keyboard focus; always shown on a phone (no hover there). */}
                          <SidebarMenuAction showOnHover className="right-7" aria-label="Rename conversation"
                                             title="Rename" onClick={() => setEditingId(conversation.id)}>
                            <Pencil aria-hidden />
                          </SidebarMenuAction>
                          <SidebarMenuAction showOnHover aria-label="Delete conversation" title="Delete"
                                             onClick={() => remove(conversation.id, name)}>
                            <Trash2 aria-hidden />
                          </SidebarMenuAction>
                        </>
                      )}
                    </SidebarMenuItem>
                  )
                })}
              </SidebarMenu>
            </SidebarGroup>
          ))}
        </nav>
      </SidebarContent>

      <SidebarFooter className="p-3">
        <p className="px-2 text-xs leading-5 text-sidebar-foreground/60">
          History is kept in this browser only. Clearing the browser's site data removes it.
        </p>
      </SidebarFooter>
    </Sidebar>
  )
}
